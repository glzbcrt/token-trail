#include "block.h"
#include "inference.h"
#include "embedding.h"
#include "profiling.h"
#include "etw.h"
#include "cuda_precision.cuh"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int HIDDEN = MODEL_HIDDEN_SIZE;
static const int INTERMEDIATE = MODEL_INTERMEDIATE_SIZE;
static const int HEAD_DIM = MODEL_HEAD_DIMENSION;
static const int QUERY_HEADS = MODEL_QUERY_HEAD_COUNT;
static const int KV_HEADS = MODEL_KV_HEAD_COUNT;
static constexpr float EPSILON = (float)MODEL_RMS_NORM_EPSILON;

/* Normalize each row by its root mean square, then apply learned weights.
   One thread reduces a row; Q/K calls treat individual heads as rows. */
template <typename T> static __global__ void rms_norm(const T *input, const T *weight, T *output, int width, int rows)
{
    int row = (int)(blockIdx.x * blockDim.x + threadIdx.x);

    if (row >= rows)
    {
        return;
    }

    const T *source = input + (size_t)row * width;
    float sum = 0.0f;

    for (int column = 0; column < width; ++column)
    {
        float value = scalar_float(source[column]);
        sum += value * value;
    }

    float scale = rsqrtf(sum / (float)width + EPSILON);

    for (int column = 0; column < width; ++column)
    {
        output[(size_t)row * width + column] =
            scalar_store<T>(scalar_float(weight[column]) * (scalar_float(source[column]) * scale));
    }
}

/* Compute input * weight^T with row-major [output_width, input_width] weights.
   Each thread produces one output scalar using a visible FP32 dot product. */
template <typename T, typename Output>
static __global__ void linear_projection(const T *input, const T *weight, Output *output, int input_width,
                                         int output_width, size_t elements)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= elements)
    {
        return;
    }

    size_t row = index / output_width;
    size_t column = index % output_width;
    float sum = 0.0f;
    /* Safetensors linear matrices are [output, input]. There are no biases.
       Each thread visibly computes one FP32 dot product, not a cuBLAS call. */
    for (int inner = 0; inner < input_width; ++inner)
    {
        sum += scalar_float(input[row * input_width + inner]) * scalar_float(weight[column * input_width + inner]);
    }

    output[index] = scalar_store<Output>(sum);
}

/* Apply position-dependent RoPE to normalized Q or K, independently per head.
   Explicit positions affect rotations, not the causal visibility of cache rows. */
template <typename T>
static __global__ void rotate_heads(const T *input, const int *positions, T *output, int heads, size_t elements)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= elements)
    {
        return;
    }

    int dimension = (int)(index % HEAD_DIM);
    size_t row = index / ((size_t)heads * HEAD_DIM);
    int pair = dimension % (HEAD_DIM / 2);
    float inverse_frequency = 1.0f / powf((float)MODEL_ROPE_THETA, (float)(2 * pair) / HEAD_DIM);
    float angle = (float)positions[row] * inverse_frequency;
    float cosine = cosf(angle);
    float sine = sinf(angle);
    /* Qwen rotates the two half-vectors, not adjacent even/odd components:
       rotate_half([a,b])=[-b,a]. Q/K RMSNorm has already run per 128-D head. */
    float partner = dimension < HEAD_DIM / 2 ? -scalar_float(input[index + HEAD_DIM / 2])
                                             : scalar_float(input[index - HEAD_DIM / 2]);
    output[index] = scalar_store<T>(scalar_float(input[index]) * cosine + partner * sine);
}

/* Fill [new_rows, query_heads, cache_capacity] scaled Q.K scores, mapping query
   heads to their shared KV head and masking future sequence rows with -infinity. */
template <typename T>
static __global__ void attention_scores(const T *query, const T *keys, float *scores, int first, int rows, int capacity)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t elements = (size_t)rows * QUERY_HEADS * capacity;

    if (index >= elements)
    {
        return;
    }

    int key_row = (int)(index % capacity);
    int head = (int)((index / capacity) % QUERY_HEADS);
    int query_row = (int)(index / ((size_t)capacity * QUERY_HEADS));

    if (key_row > first + query_row)
    {
        scores[index] = -INFINITY;

        return;
    }

    /* Two consecutive query heads share one K/V head: 0,1 -> 0; 2,3 -> 1.
       Causality is sequence order, independent of the supplied RoPE positions. */
    int kv_head = head / (QUERY_HEADS / KV_HEADS);
    const T *q = query + ((size_t)query_row * QUERY_HEADS + head) * HEAD_DIM;
    const T *k = keys + ((size_t)key_row * KV_HEADS + kv_head) * HEAD_DIM;
    float score = 0.0f;

    for (int dimension = 0; dimension < HEAD_DIM; ++dimension)
    {
        score += scalar_float(q[dimension]) * scalar_float(k[dimension]);
    }

    scores[index] = score * (1.0f / sqrtf((float)HEAD_DIM));
}

/* Convert each query/head's visible score prefix to stable probabilities.
   Subtracting the maximum avoids overflow; masked/future entries become zero. */
static __global__ void attention_softmax(float *scores, int first, int rows, int capacity)
{
    int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);

    if (index >= rows * QUERY_HEADS)
    {
        return;
    }

    int query_row = index / QUERY_HEADS;
    int visible = first + query_row + 1;
    float *row = scores + (size_t)index * capacity;
    float maximum = -INFINITY;

    for (int key = 0; key < visible; ++key)
    {
        maximum = fmaxf(maximum, row[key]);
    }

    float denominator = 0.0f;

    for (int key = 0; key < visible; ++key)
    {
        row[key] = expf(row[key] - maximum);
        denominator += row[key];
    }

    for (int key = 0; key < capacity; ++key)
    {
        row[key] = key < visible ? row[key] / denominator : 0.0f;
    }
}

/* Sum cached V rows weighted by each query/head's attention probabilities.
   The concatenated query-head contexts are projected back to hidden width next. */
template <typename T>
static __global__ void attention_values(const float *scores, const T *values, T *output, int first, int rows,
                                        int capacity)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= (size_t)rows * QUERY_HEADS * HEAD_DIM)
    {
        return;
    }

    int dimension = (int)(index % HEAD_DIM);
    int head = (int)((index / HEAD_DIM) % QUERY_HEADS);
    int row = (int)(index / (QUERY_HEADS * HEAD_DIM));
    int kv_head = head / (QUERY_HEADS / KV_HEADS);
    float sum = 0.0f;

    for (int key = 0; key <= first + row; ++key)
    {
        sum += scores[((size_t)row * QUERY_HEADS + head) * capacity + key] *
               scalar_float(values[((size_t)key * KV_HEADS + kv_head) * HEAD_DIM + dimension]);
    }

    output[index] = scalar_store<T>(sum);
}

template <typename T> static __global__ void add_residual(const T *input, const T *residual, T *output, size_t elements)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index < elements)
    {
        output[index] = scalar_store<T>(scalar_float(input[index]) + scalar_float(residual[index]));
    }
}

/* Form the gated MLP intermediate: SiLU(gate) * up, element by element. */
template <typename T> static __global__ void silu_gate(const T *gate, const T *up, T *output, size_t elements)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index < elements)
    {
        float value = scalar_float(gate[index]);
        float activated = value / (1.0f + expf(-value));
        output[index] = scalar_store<T>(activated * scalar_float(up[index]));
    }
}

static bool cuda_step(cudaError_t status, const char *operation, char *error)
{
    if (status != cudaSuccess)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "CUDA block %s failed: %s.", operation, cudaGetErrorString(status));

        return false;
    }

    return true;
}

static bool finish_stage(const char *stage, char *error)
{
    return cuda_step(cudaGetLastError(), stage, error) && cuda_step(cudaDeviceSynchronize(), stage, error);
}

static unsigned int grid(size_t elements)
{
    return (unsigned int)((elements + CUDA_THREADS_PER_BLOCK - 1) / CUDA_THREADS_PER_BLOCK);
}

template <typename T> static __global__ void check_finite(const T *values, size_t elements, int *invalid)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index < elements && !isfinite(scalar_float(values[index])))
    {
        atomicExch(invalid, 1);
    }
}

/* Reduce non-finite detection on the GPU, then inspect one host flag so errors
   identify the first bad stage rather than returning NaN/Inf as valid output. */
template <typename T>
static bool finite_activation(const T *values, size_t elements, int *device_invalid, const char *name, char *error)
{
    if (!cuda_step(cudaMemset(device_invalid, 0, sizeof(int)), "reset finite check", error))
    {
        return false;
    }

    profiling_begin("kernel:check_finite");
    check_finite<<<grid(elements), CUDA_THREADS_PER_BLOCK>>>(values, elements, device_invalid);
    profiling_end();
    int invalid = 0;

    if (!cuda_step(cudaGetLastError(), "finite check launch", error) ||
        !cuda_step(cudaMemcpy(&invalid, device_invalid, sizeof(int), cudaMemcpyDeviceToHost), "finite check result",
                   error))
    {
        return false;
    }

    if (invalid)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Non-finite block activation: %s.", name);

        return false;
    }

    return true;
}

/* Execute one layer on rows [first, first + rows), using existing prefix KV.
   Borrow all device buffers; append rotated K/raw V and write staged activations.
   Attention and gated MLP each add a residual; callers manage logical lengths. */
template <typename T>
static bool decoder_span(T *const *device_weights, T *const *stages, T *key_cache, T *value_cache, int *positions,
                         float *scores, int *invalid, int first, int rows, int capacity, char *error)
{
    T *span[BLOCK_STAGE_COUNT];

    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        span[stage] = stages[stage] + (size_t)first * block_stage_width((BlockStage)stage);
    }
#define FINISH(stage)                                                                                                  \
    if (!finish_stage((stage), error))                                                                                 \
    {                                                                                                                  \
        return false;                                                                                                  \
    }
#define FINISH_TENSOR(stage)                                                                                           \
    FINISH(block_stage_name(stage));                                                                                   \
    if (!finite_activation(span[stage], (size_t)rows * block_stage_width(stage), invalid, block_stage_name(stage),     \
                           error))                                                                                     \
    {                                                                                                                  \
        return false;                                                                                                  \
    }

    profiling_begin("kernel:rms_norm");
    rms_norm<<<grid(rows), CUDA_THREADS_PER_BLOCK>>>(span[BLOCK_EMBEDDING], device_weights[BLOCK_INPUT_NORM],
                                                     span[BLOCK_NORMALIZED_INPUT], HIDDEN, rows);
    profiling_end();
    FINISH_TENSOR(BLOCK_NORMALIZED_INPUT);
    const BlockWeight projection_weights[] = {BLOCK_QUERY_WEIGHT, BLOCK_KEY_WEIGHT, BLOCK_VALUE_WEIGHT};
    const BlockStage projection_stages[] = {BLOCK_QUERY, BLOCK_KEY, BLOCK_VALUE};

    for (int index = 0; index < 3; ++index)
    {
        int width = block_stage_width(projection_stages[index]);
        size_t elements = (size_t)rows * width;
        profiling_begin("kernel:linear_projection");
        linear_projection<<<grid(elements), CUDA_THREADS_PER_BLOCK>>>(
            span[BLOCK_NORMALIZED_INPUT], device_weights[projection_weights[index]], span[projection_stages[index]],
            HIDDEN, width, elements);
        profiling_end();
        FINISH_TENSOR(projection_stages[index]);
    }

    profiling_begin("kernel:rms_norm");
    rms_norm<<<grid(rows * QUERY_HEADS), CUDA_THREADS_PER_BLOCK>>>(span[BLOCK_QUERY], device_weights[BLOCK_QUERY_NORM],
                                                                   span[BLOCK_NORMALIZED_QUERY], HEAD_DIM,
                                                                   rows * QUERY_HEADS);
    profiling_end();
    FINISH_TENSOR(BLOCK_NORMALIZED_QUERY);
    profiling_begin("kernel:rms_norm");
    rms_norm<<<grid(rows * KV_HEADS), CUDA_THREADS_PER_BLOCK>>>(span[BLOCK_KEY], device_weights[BLOCK_KEY_NORM],
                                                                span[BLOCK_NORMALIZED_KEY], HEAD_DIM, rows * KV_HEADS);
    profiling_end();
    FINISH_TENSOR(BLOCK_NORMALIZED_KEY);
    profiling_begin("kernel:rotate_heads");
    rotate_heads<<<grid((size_t)rows * QUERY_HEADS * HEAD_DIM), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_NORMALIZED_QUERY], positions + first, span[BLOCK_ROTATED_QUERY], QUERY_HEADS,
        (size_t)rows * QUERY_HEADS * HEAD_DIM);
    profiling_end();
    FINISH_TENSOR(BLOCK_ROTATED_QUERY);
    profiling_begin("kernel:rotate_heads");
    rotate_heads<<<grid((size_t)rows * KV_HEADS * HEAD_DIM), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_NORMALIZED_KEY], positions + first, span[BLOCK_ROTATED_KEY], KV_HEADS,
        (size_t)rows * KV_HEADS * HEAD_DIM);
    profiling_end();
    FINISH_TENSOR(BLOCK_ROTATED_KEY);

    size_t cache_bytes = (size_t)rows * KV_HEADS * HEAD_DIM * sizeof(T);
    size_t cache_offset = (size_t)first * KV_HEADS * HEAD_DIM;

    if (key_cache != stages[BLOCK_ROTATED_KEY] &&
        !cuda_step(cudaMemcpy(key_cache + cache_offset, span[BLOCK_ROTATED_KEY], cache_bytes, cudaMemcpyDeviceToDevice),
                   "append rotated key cache", error))
    {
        return false;
    }

    if (value_cache != stages[BLOCK_VALUE] &&
        !cuda_step(cudaMemcpy(value_cache + cache_offset, span[BLOCK_VALUE], cache_bytes, cudaMemcpyDeviceToDevice),
                   "append value cache", error))
    {
        return false;
    }

    profiling_begin("kernel:attention_scores");
    attention_scores<<<grid((size_t)rows * QUERY_HEADS * capacity), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_ROTATED_QUERY], key_cache, scores, first, rows, capacity);
    profiling_end();
    FINISH("causal grouped-query scores");
    profiling_begin("kernel:attention_softmax");
    attention_softmax<<<grid(rows * QUERY_HEADS), CUDA_THREADS_PER_BLOCK>>>(scores, first, rows, capacity);
    profiling_end();
    FINISH("stable attention softmax");

    if (!finite_activation(scores, (size_t)rows * QUERY_HEADS * capacity, invalid, "attention_probabilities", error))
    {
        return false;
    }

    profiling_begin("kernel:attention_values");
    attention_values<<<grid((size_t)rows * QUERY_HEADS * HEAD_DIM), CUDA_THREADS_PER_BLOCK>>>(
        scores, value_cache, span[BLOCK_CONTEXT], first, rows, capacity);
    profiling_end();
    FINISH_TENSOR(BLOCK_CONTEXT);
    profiling_begin("kernel:linear_projection");
    linear_projection<<<grid((size_t)rows * HIDDEN), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_CONTEXT], device_weights[BLOCK_ATTENTION_WEIGHT], span[BLOCK_ATTENTION_OUTPUT],
        QUERY_HEADS * HEAD_DIM, HIDDEN, (size_t)rows * HIDDEN);
    profiling_end();
    FINISH_TENSOR(BLOCK_ATTENTION_OUTPUT);
    profiling_begin("kernel:add_residual");
    add_residual<<<grid((size_t)rows * HIDDEN), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_ATTENTION_OUTPUT], span[BLOCK_EMBEDDING], span[BLOCK_AFTER_ATTENTION], (size_t)rows * HIDDEN);
    profiling_end();
    FINISH_TENSOR(BLOCK_AFTER_ATTENTION);
    profiling_begin("kernel:rms_norm");
    rms_norm<<<grid(rows), CUDA_THREADS_PER_BLOCK>>>(span[BLOCK_AFTER_ATTENTION], device_weights[BLOCK_POST_NORM],
                                                     span[BLOCK_NORMALIZED_MLP], HIDDEN, rows);
    profiling_end();
    FINISH_TENSOR(BLOCK_NORMALIZED_MLP);
    profiling_begin("kernel:linear_projection");
    linear_projection<<<grid((size_t)rows * INTERMEDIATE), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_NORMALIZED_MLP], device_weights[BLOCK_GATE_WEIGHT], span[BLOCK_GATE], HIDDEN, INTERMEDIATE,
        (size_t)rows * INTERMEDIATE);
    profiling_end();
    FINISH_TENSOR(BLOCK_GATE);
    profiling_begin("kernel:linear_projection");
    linear_projection<<<grid((size_t)rows * INTERMEDIATE), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_NORMALIZED_MLP], device_weights[BLOCK_UP_WEIGHT], span[BLOCK_UP], HIDDEN, INTERMEDIATE,
        (size_t)rows * INTERMEDIATE);
    profiling_end();
    FINISH_TENSOR(BLOCK_UP);
    profiling_begin("kernel:silu_gate");
    silu_gate<<<grid((size_t)rows * INTERMEDIATE), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_GATE], span[BLOCK_UP], span[BLOCK_GATED], (size_t)rows * INTERMEDIATE);
    profiling_end();
    FINISH_TENSOR(BLOCK_GATED);
    profiling_begin("kernel:linear_projection");
    linear_projection<<<grid((size_t)rows * HIDDEN), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_GATED], device_weights[BLOCK_DOWN_WEIGHT], span[BLOCK_MLP_OUTPUT], INTERMEDIATE, HIDDEN,
        (size_t)rows * HIDDEN);
    profiling_end();
    FINISH_TENSOR(BLOCK_MLP_OUTPUT);
    profiling_begin("kernel:add_residual");
    add_residual<<<grid((size_t)rows * HIDDEN), CUDA_THREADS_PER_BLOCK>>>(
        span[BLOCK_MLP_OUTPUT], span[BLOCK_AFTER_ATTENTION], span[BLOCK_OUTPUT], (size_t)rows * HIDDEN);
    profiling_end();
    FINISH_TENSOR(BLOCK_OUTPUT);
#undef FINISH
#undef FINISH_TENSOR
    return true;
}

extern "C" bool gpu_decoder_block(const float *embeddings, const BlockWeights *weights, const BlockRequest *request,
                                  BlockResult *result, char *error)
{
    float *device_weights[BLOCK_WEIGHT_COUNT] = {0};
    float *stages[BLOCK_STAGE_COUNT] = {0};
    float *scores = NULL;
    int *positions = NULL;
    int *invalid = NULL;
    bool success = false;
    int count = request->count;
    int cache_length = 0;
    size_t scores_elements = (size_t)count * QUERY_HEADS * count;

    if (request->positions == NULL || count < 1 || count > MODEL_POSITION_LIMIT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid block token count.");

        return false;
    }

#define CUDA_STEP(expression)                                                                                          \
    if (!cuda_step((expression), #expression, error))                                                                  \
    {                                                                                                                  \
        goto cleanup;                                                                                                  \
    }

    CUDA_STEP(cudaSetDevice(0));

    for (int index = 0; index < BLOCK_WEIGHT_COUNT; ++index)
    {
        size_t bytes = weights->elements[index] * sizeof(float);
        CUDA_STEP(cudaMalloc((void **)&device_weights[index], bytes));
        CUDA_STEP(cudaMemcpy(device_weights[index], weights->values[index], bytes, cudaMemcpyHostToDevice));
    }

    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        size_t bytes = (size_t)count * block_stage_width((BlockStage)stage) * sizeof(float);
        CUDA_STEP(cudaMalloc((void **)&stages[stage], bytes));
    }

    CUDA_STEP(cudaMalloc((void **)&scores, scores_elements * sizeof(float)));
    CUDA_STEP(cudaMalloc((void **)&positions, (size_t)count * sizeof(int)));
    CUDA_STEP(cudaMalloc((void **)&invalid, sizeof(int)));
    CUDA_STEP(cudaMemcpy(positions, request->positions, (size_t)count * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_STEP(cudaMemcpy(stages[BLOCK_EMBEDDING], embeddings, (size_t)count * HIDDEN * sizeof(float),
                         cudaMemcpyHostToDevice));

    /* Prefill processes all rows together. Cached mode appends one rotated key
       and unrotated value at a time; it never recomputes earlier rows. These two
       stage buffers are the invocation's FP32 KV cache, capacity=count.
       An append can read only the initialized prefix [0, cache_length). */
    while (cache_length < count)
    {
        int first = cache_length;
        int rows = request->cached ? 1 : count;

        if (!decoder_span(device_weights, stages, stages[BLOCK_ROTATED_KEY], stages[BLOCK_VALUE], positions, scores,
                          invalid, first, rows, count, error))
        {
            goto cleanup;
        }

        cache_length += rows;
    }

    result->count = count;

    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        if (!request->trace && stage != BLOCK_OUTPUT)
        {
            continue;
        }

        size_t elements = (size_t)count * block_stage_width((BlockStage)stage);
        result->values[stage] = (float *)malloc(elements * sizeof(float));

        if (result->values[stage] == NULL)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate block result: %s.",
                     block_stage_name((BlockStage)stage));
            goto cleanup;
        }

        CUDA_STEP(cudaMemcpy(result->values[stage], stages[stage], elements * sizeof(float), cudaMemcpyDeviceToHost));

        for (size_t index = 0; index < elements; ++index)
        {
            if (!isfinite(result->values[stage][index]))
            {
                snprintf(error, MODEL_ERROR_CAPACITY, "Non-finite block result: %s at element %zu.",
                         block_stage_name((BlockStage)stage), index);
                goto cleanup;
            }
        }
    }

    success = true;

cleanup:
    /* Preserve an execution failure; a cleanup failure also prevents success.
       Nothing is global: every KV/cache/workspace allocation ends here. */
    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        if (stages[stage] != NULL)
        {
            cudaError_t status = cudaFree(stages[stage]);

            if (success && !cuda_step(status, "free activation", error))
            {
                success = false;
            }
        }
    }

    for (int index = 0; index < BLOCK_WEIGHT_COUNT; ++index)
    {
        if (device_weights[index] != NULL)
        {
            cudaError_t status = cudaFree(device_weights[index]);

            if (success && !cuda_step(status, "free weight", error))
            {
                success = false;
            }
        }
    }

    if (scores != NULL)
    {
        cudaError_t status = cudaFree(scores);

        if (success && !cuda_step(status, "free scores", error))
        {
            success = false;
        }
    }

    if (positions != NULL)
    {
        cudaError_t status = cudaFree(positions);

        if (success && !cuda_step(status, "free positions", error))
        {
            success = false;
        }
    }

    if (invalid != NULL)
    {
        cudaError_t status = cudaFree(invalid);

        if (success && !cuda_step(status, "free finite check", error))
        {
            success = false;
        }
    }

    if (!success)
    {
        block_result_free(result);
    }
#undef CUDA_STEP
    return success;
}

template <typename T>
static __global__ void export_rows(const T *source, float *destination, size_t pitch, int width, size_t elements)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (index < elements)
    {
        destination[index] = scalar_float(source[(index / width) * pitch + index % width]);
    }
}

template <typename T>
static bool copy_host_rows(float *destination, size_t destination_pitch, const T *source, size_t source_pitch,
                           int width, int rows, float *scratch, char *error)
{
    if constexpr (sizeof(T) == sizeof(float))
    {
        return cuda_step(cudaMemcpy2D(destination, destination_pitch * sizeof(float), source, source_pitch * sizeof(T),
                                      (size_t)width * sizeof(float), rows, cudaMemcpyDeviceToHost),
                         "copy FP32 rows", error);
    }
    else
    {
        /* Reuse the vocabulary scratch instead of allocating an FP32 shadow cache. */
        const int row_limit = MODEL_VOCABULARY_SIZE / width;

        for (int first = 0; first < rows;)
        {
            int count = rows - first < row_limit ? rows - first : row_limit;
            size_t elements = (size_t)count * width;
            profiling_begin("kernel:export_fp32");
            export_rows<<<grid(elements), CUDA_THREADS_PER_BLOCK>>>(source + (size_t)first * source_pitch, scratch,
                                                                    source_pitch, width, elements);
            profiling_end();

            if (!cuda_step(cudaGetLastError(), "BF16 export launch", error) ||
                !cuda_step(cudaMemcpy2D(destination + (size_t)first * destination_pitch,
                                        destination_pitch * sizeof(float), scratch, (size_t)width * sizeof(float),
                                        (size_t)width * sizeof(float), count, cudaMemcpyDeviceToHost),
                           "copy BF16-expanded rows", error))
            {
                return false;
            }

            first += count;
        }

        return true;
    }
}

/* Copy only requested sequence rows within the current span to host trace slots,
   retaining output_indices order even when evaluation advances one row at a time. */
template <typename T>
static bool trace_rows(float *destination, const T *source, const LogitsRequest *request, int first, int rows,
                       float *scratch, char *error)
{
    for (int output = 0; output < request->output_count; ++output)
    {
        int index = request->output_indices[output];

        if (index >= first && index < first + rows &&
            !copy_host_rows(destination + (size_t)output * HIDDEN, HIDDEN, source + (size_t)index * HIDDEN, HIDDEN,
                            HIDDEN, 1, scratch, error))
        {
            return false;
        }
    }

    return true;
}

static void release_device(void *pointer, bool *success, char *error)
{
    if (pointer != NULL)
    {
        cudaError_t status = cudaFree(pointer);

        if (*success && !cuda_step(status, "release full-model buffer", error))
        {
            *success = false;
        }
    }
}

static const int VOCABULARY = MODEL_VOCABULARY_SIZE;

/* Host bookkeeping owns the device pointers below. Weights and per-layer KV
   survive appends; stage/scores buffers are reused across layers. Logical
   lengths bound readable history, and failed prevents reusing partial execution. */
struct GpuDecoder
{
    int capacity;
    int length;
    int reused_prefix;
    bool failed;
    bool bf16;
    void *embedding;
    void *final_norm;
    void *layer_weights[MODEL_LAYER_COUNT][BLOCK_WEIGHT_COUNT];
    void *keys[MODEL_LAYER_COUNT];
    void *values[MODEL_LAYER_COUNT];
    int cache_lengths[MODEL_LAYER_COUNT];
    void *stages[BLOCK_STAGE_COUNT];
    float *scores;
    float *logits;
    int *ids;
    int *positions;
    int *host_positions;
    int *host_tokens;
    int *invalid;
};

extern "C" bool gpu_decoder_close(GpuDecoder *decoder, char *error)
{
    bool success = true;

    if (decoder == NULL)
    {
        return true;
    }

    for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
    {
        for (int weight = 0; weight < BLOCK_WEIGHT_COUNT; ++weight)
        {
            release_device(decoder->layer_weights[layer][weight], &success, error);
        }

        release_device(decoder->keys[layer], &success, error);
        release_device(decoder->values[layer], &success, error);
    }

    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        release_device(decoder->stages[stage], &success, error);
    }

    release_device(decoder->embedding, &success, error);
    release_device(decoder->final_norm, &success, error);
    release_device(decoder->scores, &success, error);
    release_device(decoder->logits, &success, error);
    release_device(decoder->ids, &success, error);
    release_device(decoder->positions, &success, error);
    release_device(decoder->invalid, &success, error);
    free(decoder->host_positions);
    free(decoder->host_tokens);
    free(decoder);

    return success;
}

static bool upload_tensor(void **destination, const void *source, size_t bytes, const char *name, const uint64_t *shape,
                          bool bf16, char *error)
{
    const char *dtype = bf16 ? "BF16" : "FP32";
    profiling_tensor_loaded(name, shape[1] == 0 ? 1 : 2, shape, dtype);
    cudaError_t allocated = cudaMalloc(destination, bytes);

    if (!cuda_step(allocated, "allocate tensor GPU weights", error))
    {
        engine_etw_tensor_allocation_failed(name, bytes, (int)allocated);
        profiling_end();

        return false;
    }

    profiling_tensor_gpu("allocated", name, bytes, true, dtype);
    engine_etw_tensor_allocated(name, bytes);
    profiling_tensor_gpu("copy", name, bytes, false, dtype);
    engine_etw_tensor_copy_begin(name, bytes);
    cudaError_t copied = cudaMemcpy(*destination, source, bytes, cudaMemcpyHostToDevice);
    engine_etw_tensor_copy_end(name, bytes, (int)copied);
    profiling_end();
    profiling_end();

    return cuda_step(copied, "copy tensor weights to GPU", error);
}

static size_t decoder_required_bytes(int capacity, bool bf16)
{
    size_t hidden = HIDDEN;
    size_t layer_weights = 2 * hidden + 2 * HEAD_DIM + 2 * hidden * MODEL_QUERY_WIDTH + 2 * hidden * MODEL_KV_WIDTH +
                           3 * hidden * INTERMEDIATE;
    size_t elements = (size_t)VOCABULARY * hidden + hidden + MODEL_LAYER_COUNT * layer_weights;
    elements += (size_t)2 * MODEL_LAYER_COUNT * capacity * MODEL_KV_WIDTH;

    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        elements += (size_t)capacity * block_stage_width((BlockStage)stage);
    }

    size_t bytes = elements * (bf16 ? BF16_ELEMENT_BYTES : sizeof(float));
    bytes += ((size_t)capacity * QUERY_HEADS * capacity + VOCABULARY) * sizeof(float);
    bytes += ((size_t)2 * capacity + 1) * sizeof(int);
    /* Leave room for allocator granularity and driver bookkeeping beyond the
       CUDA context, which cudaMemGetInfo already accounts for. */
    return bytes + (size_t)64 * 1024 * 1024;
}

extern "C" bool gpu_decoder_check(int capacity, bool bf16, char *error)
{
    if (capacity < 1 || capacity > MODEL_POSITION_LIMIT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid decoder capacity; require 1..%d.", MODEL_POSITION_LIMIT);
        return false;
    }

    int count = 0;
    cudaError_t status = cudaGetDeviceCount(&count);

    if (status != cudaSuccess || count == 0)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "GPU compatibility check failed: %s. An NVIDIA CUDA GPU and a compatible NVIDIA driver are "
                 "required; there is no CPU fallback. Install/update the driver and check CUDA_VISIBLE_DEVICES.",
                 status == cudaSuccess ? "no visible CUDA device" : cudaGetErrorString(status));
        return false;
    }

    cudaDeviceProp properties = {};

    if (!cuda_step(cudaSetDevice(0), "GPU compatibility: select CUDA device 0", error) ||
        !cuda_step(cudaGetDeviceProperties(&properties, 0), "GPU compatibility: read device properties", error))
    {
        return false;
    }

    if (bf16 && properties.major < 8)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "GPU compatibility check failed: %s (compute %d.%d) does not support "
                 "the BF16 workload; use an NVIDIA Ampere or newer GPU.",
                 properties.name, properties.major, properties.minor);
        return false;
    }

    cudaFuncAttributes attributes = {};
    status = bf16 ? cudaFuncGetAttributes(&attributes, rms_norm<__nv_bfloat16>)
                  : cudaFuncGetAttributes(&attributes, rms_norm<float>);

    if (status != cudaSuccess)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "GPU compatibility check failed: %s (compute %d.%d) cannot load this server's CUDA kernels: %s. "
                 "Update the NVIDIA driver or use a server build targeting this GPU.",
                 properties.name, properties.major, properties.minor, cudaGetErrorString(status));
        return false;
    }

    size_t available = 0;
    size_t total = 0;

    if (!cuda_step(cudaMemGetInfo(&available, &total), "GPU compatibility: query available GPU memory", error))
    {
        return false;
    }

    size_t required = decoder_required_bytes(capacity, bf16);
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;

    if (available < required)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "GPU compatibility check failed: %s has %.2f GiB free (%.2f GiB total); %s with --context-size %d "
                 "needs approximately %.2f GiB including 64 MiB headroom. Close other GPU applications, reduce "
                 "--context-size, or use --bf16.",
                 properties.name, available / gib, total / gib, bf16 ? "BF16" : "FP32", capacity, required / gib);
        return false;
    }

    printf("GPU check passed: CUDA device 0, %s (compute %d.%d), %.2f GiB free / %.2f GiB total; "
           "%s workload budget %.2f GiB.\n\n",
           properties.name, properties.major, properties.minor, available / gib, total / gib, bf16 ? "BF16" : "FP32",
           required / gib);
    return true;
}

/* Upload the embedding/final norm and one host layer at a time, retaining all
   device weights. Allocate fixed-capacity caches/scratch; unwind partial loads. */
template <typename T> static bool open_decoder(Model *model, int capacity, GpuDecoder **output, char *error)
{
    constexpr bool bf16 = sizeof(T) == BF16_ELEMENT_BYTES;
    void *host_weights = NULL;
    BlockWeights host_layer = {0};
    bool success = false;
    int device_count = 0;
    cudaDeviceProp properties = {};
    char cleanup_error[MODEL_ERROR_CAPACITY];
    const uint64_t embedding_shape[] = {VOCABULARY, HIDDEN};
    const uint64_t norm_shape[] = {HIDDEN, 0};
    engine_etw_set_precision(bf16);
    engine_etw_load_begin(capacity, model_weights_path(model), model_weights_native_path(model));
    *output = NULL;

    if (capacity < 1 || capacity > MODEL_POSITION_LIMIT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid decoder capacity; require 1..%d.", MODEL_POSITION_LIMIT);
        engine_etw_load_end(false, error);

        return false;
    }

    GpuDecoder *decoder = (GpuDecoder *)calloc(1, sizeof(*decoder));

    if (decoder == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate GPU decoder.");
        engine_etw_load_end(false, error);

        return false;
    }

    decoder->capacity = capacity;
    decoder->bf16 = bf16;
    decoder->host_positions = (int *)malloc((size_t)capacity * sizeof(int));
    decoder->host_tokens = (int *)malloc((size_t)capacity * sizeof(int));

    if (decoder->host_positions == NULL || decoder->host_tokens == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate decoder host history.");
        free(decoder->host_positions);
        free(decoder->host_tokens);
        free(decoder);
        engine_etw_load_end(false, error);

        return false;
    }

#define CUDA_STEP(expression)                                                                                          \
    if (!cuda_step((expression), #expression, error))                                                                  \
    {                                                                                                                  \
        goto cleanup;                                                                                                  \
    }

    CUDA_STEP(cudaGetDeviceCount(&device_count));

    if (device_count == 0)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "CUDA has no available GPU; no CPU inference fallback.");
        goto cleanup;
    }

    CUDA_STEP(cudaSetDevice(0));

    if (bf16)
    {
        CUDA_STEP(cudaGetDeviceProperties(&properties, 0));

        if (properties.major < 8)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "BF16 requires an NVIDIA Ampere or newer GPU.");
            goto cleanup;
        }
    }

    if (!model_load_embedding_weights(model, bf16, &host_weights, error))
    {
        goto cleanup;
    }

    if (!upload_tensor(&decoder->embedding, host_weights, (size_t)VOCABULARY * HIDDEN * sizeof(T),
                       "model.embed_tokens.weight", embedding_shape, bf16, error))
    {
        goto cleanup;
    }

    free(host_weights);
    host_weights = NULL;

    if (!model_load_final_norm(model, bf16, &host_weights, error))
    {
        goto cleanup;
    }

    if (!upload_tensor(&decoder->final_norm, host_weights, HIDDEN * sizeof(T), "model.norm.weight", norm_shape, bf16,
                       error))
    {
        goto cleanup;
    }

    free(host_weights);
    host_weights = NULL;

    for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
    {
        if (!model_load_layer_weights(model, layer, bf16, &host_layer, error))
        {
            goto cleanup;
        }

        for (int weight = 0; weight < BLOCK_WEIGHT_COUNT; ++weight)
        {
            size_t bytes = host_layer.elements[weight] * sizeof(T);

            if (!upload_tensor(&decoder->layer_weights[layer][weight], host_layer.values[weight], bytes,
                               host_layer.names[weight], host_layer.shapes[weight], bf16, error))
            {
                goto cleanup;
            }
        }

        model_free_block_weights(&host_layer);
        size_t cache_bytes = (size_t)capacity * KV_HEADS * HEAD_DIM * sizeof(T);
        CUDA_STEP(cudaMalloc((void **)&decoder->keys[layer], cache_bytes));
        CUDA_STEP(cudaMalloc((void **)&decoder->values[layer], cache_bytes));
    }

    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        size_t bytes = (size_t)capacity * block_stage_width((BlockStage)stage) * sizeof(T);
        CUDA_STEP(cudaMalloc((void **)&decoder->stages[stage], bytes));
    }

    CUDA_STEP(cudaMalloc((void **)&decoder->scores, (size_t)capacity * QUERY_HEADS * capacity * sizeof(float)));
    CUDA_STEP(cudaMalloc((void **)&decoder->logits, (size_t)VOCABULARY * sizeof(float)));
    CUDA_STEP(cudaMalloc((void **)&decoder->ids, (size_t)capacity * sizeof(int)));
    CUDA_STEP(cudaMalloc((void **)&decoder->positions, (size_t)capacity * sizeof(int)));
    CUDA_STEP(cudaMalloc((void **)&decoder->invalid, sizeof(int)));
    success = true;

cleanup:
    free(host_weights);
    model_free_block_weights(&host_layer);

    if (success)
    {
        *output = decoder;
    }
    else
    {
        gpu_decoder_close(decoder, cleanup_error);
    }

    engine_etw_load_end(success, success ? NULL : error);
#undef CUDA_STEP
    return success;
}

extern "C" bool gpu_decoder_open(Model *model, int capacity, bool bf16, GpuDecoder **output, char *error)
{
    return bf16 ? open_decoder<__nv_bfloat16>(model, capacity, output, error)
                : open_decoder<float>(model, capacity, output, error);
}

template <typename T> static bool project_row_typed(GpuDecoder *decoder, int index, float *logits, char *error)
{
    profiling_begin("kernel:linear_projection");
    linear_projection<<<grid(VOCABULARY), CUDA_THREADS_PER_BLOCK>>>(
        static_cast<const T *>(decoder->stages[BLOCK_NORMALIZED_INPUT]) + (size_t)index * HIDDEN,
        static_cast<const T *>(decoder->embedding), decoder->logits, HIDDEN, VOCABULARY, VOCABULARY);
    profiling_end();

    return finish_stage("tied vocabulary projection", error) &&
           finite_activation(decoder->logits, VOCABULARY, decoder->invalid, "logits", error) &&
           cuda_step(cudaMemcpy(logits, decoder->logits, (size_t)VOCABULARY * sizeof(float), cudaMemcpyDeviceToHost),
                     "copy vocabulary logits", error);
}

static bool project_row(GpuDecoder *decoder, int index, float *logits, char *error)
{
    return decoder->bf16 ? project_row_typed<__nv_bfloat16>(decoder, index, logits, error)
                         : project_row_typed<float>(decoder, index, logits, error);
}

static bool copy_hidden_row(GpuDecoder *decoder, int index, float *hidden, char *error)
{
    size_t offset = (size_t)index * HIDDEN;

    return decoder->bf16
               ? copy_host_rows(hidden, HIDDEN,
                                static_cast<const __nv_bfloat16 *>(decoder->stages[BLOCK_NORMALIZED_INPUT]) + offset,
                                HIDDEN, HIDDEN, 1, decoder->logits, error)
               : copy_host_rows(hidden, HIDDEN,
                                static_cast<const float *>(decoder->stages[BLOCK_NORMALIZED_INPUT]) + offset, HIDDEN,
                                HIDDEN, 1, decoder->logits, error);
}

/* Evaluate new host IDs through embeddings, every layer, and tied projection.
   Retain selected diagnostic rows, or observe all new rows in one host buffer.
   Commit length after success;
   execution failures leave the decoder poisoned rather than rolling KV back. */
template <typename T>
static bool append_span_typed(GpuDecoder *decoder, const int *token_ids, const int *host_positions, int rows,
                              const LogitsRequest *request, LogitsResult *result, GpuLogitsObserver observer,
                              void *context, char *error)
{
    const int first = decoder->length;

    if (decoder->failed || rows < 1 || rows > decoder->capacity - first)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Decoder failed or append exceeds remaining capacity.");

        return false;
    }

    for (int row = 0; row < rows; ++row)
    {
        if (token_ids[row] < 0 || token_ids[row] >= VOCABULARY || host_positions[row] < 0 ||
            host_positions[row] >= BLOCK_POSITION_LIMIT)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid decoder token ID or position.");

            return false;
        }
    }

    decoder->failed = true;
#define CUDA_STEP(expression)                                                                                          \
    if (!cuda_step((expression), #expression, error))                                                                  \
    {                                                                                                                  \
        return false;                                                                                                  \
    }

    CUDA_STEP(cudaMemcpy(decoder->ids + first, token_ids, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_STEP(
        cudaMemcpy(decoder->positions + first, host_positions, (size_t)rows * sizeof(int), cudaMemcpyHostToDevice));
    {
        size_t offset = (size_t)first * HIDDEN;
        T *stages[BLOCK_STAGE_COUNT];

        for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
        {
            stages[stage] = static_cast<T *>(decoder->stages[stage]);
        }

        bool embedded;
        if constexpr (sizeof(T) == BF16_ELEMENT_BYTES)
        {
            embedded = gpu_embeddings_device_bf16(decoder->embedding, decoder->ids + first, rows,
                                                  stages[BLOCK_EMBEDDING] + offset, error);
        }
        else
        {
            embedded = gpu_embeddings_device(static_cast<const T *>(decoder->embedding), decoder->ids + first, rows,
                                             stages[BLOCK_EMBEDDING] + offset, error);
        }

        if (!embedded)
        {
            return false;
        }

        if (request->sequence.trace &&
            !trace_rows(result->embeddings, stages[BLOCK_EMBEDDING], request, first, rows, decoder->logits, error))
        {
            return false;
        }

        for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
        {
            if (decoder->cache_lengths[layer] != first || rows > decoder->capacity - decoder->cache_lengths[layer])
            {
                snprintf(error, MODEL_ERROR_CAPACITY, "Layer %d cache bounds or history mismatch.", layer);

                return false;
            }

            if (layer > 0)
            {
                CUDA_STEP(cudaMemcpy(stages[BLOCK_EMBEDDING] + offset, stages[BLOCK_OUTPUT] + offset,
                                     (size_t)rows * HIDDEN * sizeof(T), cudaMemcpyDeviceToDevice));
            }

            T *weights[BLOCK_WEIGHT_COUNT];

            for (int weight = 0; weight < BLOCK_WEIGHT_COUNT; ++weight)
            {
                weights[weight] = static_cast<T *>(decoder->layer_weights[layer][weight]);
            }

            if (!decoder_span(weights, stages, static_cast<T *>(decoder->keys[layer]),
                              static_cast<T *>(decoder->values[layer]), decoder->positions, decoder->scores,
                              decoder->invalid, first, rows, decoder->capacity, error))
            {
                char detail[MODEL_ERROR_CAPACITY];
                memcpy(detail, error, sizeof(detail));
                snprintf(error, MODEL_ERROR_CAPACITY, "Layer %d: %.470s", layer, detail);

                return false;
            }

            decoder->cache_lengths[layer] += rows;

            if (request->sequence.trace && !trace_rows(result->layer_outputs[layer], stages[BLOCK_OUTPUT], request,
                                                       first, rows, decoder->logits, error))
            {
                return false;
            }
        }

        T *normalized = stages[BLOCK_NORMALIZED_INPUT];
        profiling_begin("kernel:rms_norm");
        rms_norm<<<grid(rows), CUDA_THREADS_PER_BLOCK>>>(stages[BLOCK_OUTPUT] + offset,
                                                         static_cast<const T *>(decoder->final_norm),
                                                         normalized + offset, HIDDEN, rows);
        profiling_end();

        if (!finish_stage("final RMSNorm", error) ||
            !finite_activation(normalized + offset, (size_t)rows * HIDDEN, decoder->invalid, "final_normalized", error))
        {
            return false;
        }

        if (request->sequence.trace &&
            !trace_rows(result->final_normalized, normalized, request, first, rows, decoder->logits, error))
        {
            return false;
        }

        int outputs = observer == NULL ? request->output_count : rows;

        for (int output = 0; output < outputs; ++output)
        {
            int index = observer == NULL ? request->output_indices[output] : first + output;

            if (index < first || index >= first + rows)
            {
                continue;
            }

            float *host_logits = result->logits + (observer == NULL ? (size_t)output * VOCABULARY : 0);

            if (!project_row(decoder, index, host_logits, error))
            {
                return false;
            }

            if (observer != NULL)
            {
                observer(context, index, host_logits);
            }
        }
    }

    memcpy(decoder->host_tokens + first, token_ids, (size_t)rows * sizeof(int));
    decoder->length += rows;
    decoder->failed = false;
    engine_etw_cache_append(first, token_ids, rows);
#undef CUDA_STEP
    return true;
}

static bool append_span(GpuDecoder *decoder, const int *token_ids, const int *host_positions, int rows,
                        const LogitsRequest *request, LogitsResult *result, GpuLogitsObserver observer, void *context,
                        char *error)
{
    return decoder->bf16 ? append_span_typed<__nv_bfloat16>(decoder, token_ids, host_positions, rows, request, result,
                                                            observer, context, error)
                         : append_span_typed<float>(decoder, token_ids, host_positions, rows, request, result, observer,
                                                    context, error);
}

extern "C" bool gpu_decoder_reset(GpuDecoder *decoder, char *error)
{
    if (decoder->failed)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot reset a failed GPU decoder; restart required.");

        return false;
    }

    if (!cuda_step(cudaSetDevice(0), "select resident decoder device", error))
    {
        decoder->failed = true;

        return false;
    }

    decoder->length = 0;
    decoder->reused_prefix = 0;
    memset(decoder->cache_lengths, 0, sizeof(decoder->cache_lengths));

    return true;
}

static bool reuse_prefix(GpuDecoder *decoder, const int *tokens, int count, char *error)
{
    if (decoder->failed || tokens == NULL || count < 1 || count > decoder->capacity)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Decoder failed or prompt exceeds cache capacity.");

        return false;
    }

    for (int index = 0; index < count; ++index)
    {
        if (tokens[index] < 0 || tokens[index] >= VOCABULARY)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid prompt token ID.");

            return false;
        }
    }

    if (!cuda_step(cudaSetDevice(0), "select prefix-cache device", error))
    {
        decoder->failed = true;

        return false;
    }

    int previous = decoder->length;
    int reused = 0;

    while (reused < previous && reused < count && decoder->host_tokens[reused] == tokens[reused])
    {
        ++reused;
    }

    for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
    {
        if (decoder->cache_lengths[layer] != previous)
        {
            decoder->failed = true;
            snprintf(error, MODEL_ERROR_CAPACITY, "Inconsistent layer history during prefix reuse.");

            return false;
        }
    }

    decoder->length = reused;
    decoder->reused_prefix = reused;

    for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
    {
        decoder->cache_lengths[layer] = reused;
    }

    char label[128];
    snprintf(label, sizeof(label), "kv.prefix[previous=%d,reused=%d,new=%d]", previous, reused, count - reused);
    profiling_mark(label);
    engine_etw_cache_reuse(previous, reused);

    return true;
}

extern "C" int gpu_decoder_reused_prefix(const GpuDecoder *decoder)
{
    return decoder->reused_prefix;
}

extern "C" bool gpu_decoder_prefill(GpuDecoder *decoder, const int *tokens, int count, float *logits,
                                    GpuLogitsObserver observer, void *context, char *error)
{
    if (logits == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Prompt prefill requires a logits output.");

        return false;
    }

    if (!reuse_prefix(decoder, tokens, count, error))
    {
        return false;
    }

    const int reused = decoder->length;
    /* Each append touches only its new span. Committed prefix rows in
       BLOCK_NORMALIZED_INPUT retain their final RMS-normalized hidden states. */
    if (observer != NULL || reused == count)
    {
        int first = observer != NULL ? 0 : count - 1;

        for (int index = first; index < reused; ++index)
        {
            if (!project_row(decoder, index, logits, error))
            {
                decoder->failed = true;

                return false;
            }

            if (observer != NULL)
            {
                observer(context, index, logits);
            }
        }
    }

    return reused == count ||
           gpu_decoder_append_observed(decoder, tokens + reused, count - reused, logits, observer, context, error);
}

extern "C" bool gpu_decoder_prefill_hidden(GpuDecoder *decoder, const int *tokens, int count, float *hidden,
                                           char *error)
{
    if (hidden == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Prompt prefill requires a hidden-state output.");

        return false;
    }

    if (!reuse_prefix(decoder, tokens, count, error))
    {
        return false;
    }

    int reused = decoder->length;

    if (reused < count)
    {
        return gpu_decoder_append_hidden(decoder, tokens + reused, count - reused, hidden, error);
    }

    if (!copy_hidden_row(decoder, count - 1, hidden, error))
    {
        decoder->failed = true;

        return false;
    }

    return true;
}

extern "C" bool gpu_decoder_append(GpuDecoder *decoder, const int *token_ids, int count, float *last_logits,
                                   char *error)
{
    return gpu_decoder_append_observed(decoder, token_ids, count, last_logits, NULL, NULL, error);
}

extern "C" bool gpu_decoder_append_observed(GpuDecoder *decoder, const int *token_ids, int count, float *last_logits,
                                            GpuLogitsObserver observer, void *context, char *error)
{
    LogitsRequest request = {0};
    LogitsResult result = {0};

    if (count < 1 || count > decoder->capacity - decoder->length)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Decoder append exceeds remaining capacity.");

        return false;
    }

    for (int row = 0; row < count; ++row)
    {
        decoder->host_positions[row] = decoder->length + row;
    }

    request.output_count = 1;
    int output_index = decoder->length + count - 1;
    request.output_indices = &output_index;
    result.logits = last_logits;

    return append_span(decoder, token_ids, decoder->host_positions, count, &request, &result, observer, context, error);
}

template <typename T>
static bool copy_cache_rows(GpuDecoder *decoder, const KvCacheSelection *selection, int first, int count, float *keys,
                            float *values, char *error)
{
    size_t source_pitch = (size_t)KV_HEADS * HEAD_DIM;
    size_t destination_pitch = (size_t)selection->layer_count * selection->head_count * HEAD_DIM;

    for (int layer = 0; layer < selection->layer_count; ++layer)
    {
        int id = selection->layers[layer];

        for (int head = 0; head < selection->head_count; ++head)
        {
            size_t source = ((size_t)first * KV_HEADS + selection->heads[head]) * HEAD_DIM;
            size_t destination = ((size_t)layer * selection->head_count + head) * HEAD_DIM;

            if (!copy_host_rows(keys + destination, destination_pitch,
                                static_cast<const T *>(decoder->keys[id]) + source, source_pitch, HEAD_DIM, count,
                                decoder->logits, error) ||
                !copy_host_rows(values + destination, destination_pitch,
                                static_cast<const T *>(decoder->values[id]) + source, source_pitch, HEAD_DIM, count,
                                decoder->logits, error))
            {
                return false;
            }
        }
    }

    return true;
}

extern "C" bool gpu_decoder_copy_kv(GpuDecoder *decoder, const KvCacheSelection *selection, int first, int count,
                                    float *keys, float *values, char *error)
{
    if (decoder->failed || first < 0 || count < 1 || first > decoder->length || count > decoder->length - first ||
        selection->layer_count < 1 || selection->layer_count > MODEL_LAYER_COUNT || selection->head_count < 1 ||
        selection->head_count > KV_HEADS || keys == NULL || values == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid KV export range or selection.");

        return false;
    }

    for (int layer = 0; layer < selection->layer_count; ++layer)
    {
        int id = selection->layers[layer];

        if (id < 0 || id >= MODEL_LAYER_COUNT || decoder->cache_lengths[id] != decoder->length)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "KV export requires initialized, consistent layer history.");

            return false;
        }
    }

    for (int head = 0; head < selection->head_count; ++head)
    {
        if (selection->heads[head] < 0 || selection->heads[head] >= KV_HEADS)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid KV export head.");

            return false;
        }
    }

    if (!cuda_step(cudaSetDevice(0), "select KV export device", error))
    {
        decoder->failed = true;

        return false;
    }

    bool copied = decoder->bf16 ? copy_cache_rows<__nv_bfloat16>(decoder, selection, first, count, keys, values, error)
                                : copy_cache_rows<float>(decoder, selection, first, count, keys, values, error);
    if (!copied)
    {
        decoder->failed = true;

        return false;
    }

    return true;
}

extern "C" bool gpu_decoder_append_hidden(GpuDecoder *decoder, const int *token_ids, int count, float *last_hidden,
                                          char *error)
{
    LogitsRequest request = {0};
    LogitsResult result = {0};

    if (count < 1 || count > decoder->capacity - decoder->length || last_hidden == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Hidden-state append exceeds remaining capacity or has no output.");

        return false;
    }

    for (int row = 0; row < count; ++row)
    {
        decoder->host_positions[row] = decoder->length + row;
    }

    /* No requested vocabulary rows: execute the same backbone and final norm,
       but skip every vocabulary projection and vocabulary-sized host copy. */
    if (!append_span(decoder, token_ids, decoder->host_positions, count, &request, &result, NULL, NULL, error))
    {
        return false;
    }

    if (!copy_hidden_row(decoder, decoder->length - 1, last_hidden, error))
    {
        decoder->failed = true;

        return false;
    }

    return true;
}

extern "C" bool gpu_model_logits(Model *model, const LogitsRequest *request, LogitsResult *result, char *error)
{
    const int count = request->sequence.count;
    const int outputs = request->output_count;
    GpuDecoder *decoder = NULL;
    bool success = false;
    char cleanup_error[MODEL_ERROR_CAPACITY];
    memset(result, 0, sizeof(*result));

    if (request->sequence.token_ids == NULL || request->sequence.positions == NULL || request->output_indices == NULL ||
        count < 1 || count > MODEL_POSITION_LIMIT || outputs < 1 || outputs > MODEL_POSITION_LIMIT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid logits sequence or output count.");

        return false;
    }

    for (int index = 0; index < count; ++index)
    {
        if (request->sequence.token_ids[index] < 0 || request->sequence.token_ids[index] >= VOCABULARY ||
            request->sequence.positions[index] < 0 || request->sequence.positions[index] >= BLOCK_POSITION_LIMIT)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid logits token ID or position.");

            return false;
        }
    }

    for (int output = 0; output < outputs; ++output)
    {
        if (request->output_indices[output] < 0 || request->output_indices[output] >= count)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid logits output index.");

            return false;
        }
    }
#define HOST_VALUES(pointer, elements)                                                                                 \
    pointer = (float *)malloc((size_t)(elements) * sizeof(float));                                                     \
    if (pointer == NULL)                                                                                               \
    {                                                                                                                  \
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate full-model result.");                                   \
        goto cleanup;                                                                                                  \
    }

    if (!gpu_decoder_open(model, count, false, &decoder, error))
    {
        goto cleanup;
    }

    HOST_VALUES(result->logits, (size_t)outputs * VOCABULARY);

    if (request->sequence.trace)
    {
        HOST_VALUES(result->embeddings, (size_t)outputs * HIDDEN);
        HOST_VALUES(result->final_normalized, (size_t)outputs * HIDDEN);

        for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
        {
            HOST_VALUES(result->layer_outputs[layer], (size_t)outputs * HIDDEN);
        }
    }

    for (int first = 0; first < count;)
    {
        int rows = request->sequence.cached ? 1 : count;

        if (!append_span(decoder, request->sequence.token_ids + first, request->sequence.positions + first, rows,
                         request, result, NULL, NULL, error))
        {
            goto cleanup;
        }

        first += rows;
    }

    success = true;
cleanup:
    if (!gpu_decoder_close(decoder, success ? error : cleanup_error))
    {
        success = false;
    }

    if (!success)
    {
        logits_result_free(result);
    }
#undef HOST_VALUES
    return success;
}

#include "embedding.h"
#include "model.h"
#include "profiling.h"
#include "cuda_precision.cuh"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

/* Gather row-major embedding scalars directly: one thread per output element,
   with repeated token IDs deliberately preserving order and repeated rows. */
template <typename T>
static __global__ void lookup_embeddings(const T *weights, const int *token_ids, T *rows, size_t hidden_size,
                                         size_t output_elements)
{
    size_t output_index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (output_index < output_elements)
    {
        size_t row = output_index / hidden_size;
        size_t column = output_index % hidden_size;
        rows[output_index] = weights[(size_t)token_ids[row] * hidden_size + column];
    }
}

static bool cuda_step(cudaError_t status, const char *operation, char *error)
{
    if (status != cudaSuccess)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "CUDA %s failed: %s.", operation, cudaGetErrorString(status));

        return false;
    }

    return true;
}

template <typename T>
static bool embeddings_device(const T *weights, const int *token_ids, int token_count, T *rows, char *error)
{
    size_t elements = (size_t)token_count * MODEL_HIDDEN_SIZE;
    profiling_begin("kernel:lookup_embeddings");
    lookup_embeddings<<<(unsigned int)((elements + CUDA_THREADS_PER_BLOCK - 1) / CUDA_THREADS_PER_BLOCK),
                        CUDA_THREADS_PER_BLOCK>>>(weights, token_ids, rows, MODEL_HIDDEN_SIZE, elements);
    profiling_end();

    return cuda_step(cudaGetLastError(), "embedding lookup launch", error) &&
           cuda_step(cudaDeviceSynchronize(), "embedding lookup execution", error);
}

extern "C" bool gpu_embeddings_device(const float *weights, const int *token_ids, int token_count, float *rows,
                                      char *error)
{
    return embeddings_device(weights, token_ids, token_count, rows, error);
}

extern "C" bool gpu_embeddings_device_bf16(const void *weights, const int *token_ids, int token_count, void *rows,
                                           char *error)
{
    return embeddings_device(static_cast<const __nv_bfloat16 *>(weights), token_ids, token_count,
                             static_cast<__nv_bfloat16 *>(rows), error);
}

extern "C" bool gpu_embeddings(const float *weights, int vocabulary_size, int hidden_size, const int *token_ids,
                               int token_count, float **rows, char *error)
{
    *rows = NULL;

    if (vocabulary_size != MODEL_VOCABULARY_SIZE || hidden_size != MODEL_HIDDEN_SIZE || token_ids == NULL ||
        token_count < 1 || token_count > MODEL_POSITION_LIMIT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid embedding dimensions or token count.");

        return false;
    }

    for (int index = 0; index < token_count; ++index)
    {
        if (token_ids[index] < 0 || token_ids[index] >= vocabulary_size)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid embedding token ID.");

            return false;
        }
    }

    size_t weight_bytes = (size_t)vocabulary_size * (size_t)hidden_size * sizeof(float);
    size_t output_elements = (size_t)token_count * (size_t)hidden_size;
    size_t output_bytes = output_elements * sizeof(float);
    size_t id_bytes = (size_t)token_count * sizeof(int);
    float *device_weights = NULL;
    float *device_rows = NULL;
    int *device_ids = NULL;
    float *host_rows = NULL;
    bool success = false;
    int device_count = 0;

#define CUDA_STEP(expression)                                                                                          \
    if (!cuda_step((expression), #expression, error))                                                                  \
    {                                                                                                                  \
        goto cleanup;                                                                                                  \
    }

    CUDA_STEP(cudaGetDeviceCount(&device_count));

    if (device_count == 0)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "CUDA has no available GPU; there is no CPU inference fallback.");
        goto cleanup;
    }

    CUDA_STEP(cudaSetDevice(0));
    host_rows = (float *)malloc(output_bytes);

    if (host_rows == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate embedding output.");
        goto cleanup;
    }

    /*
     * The full table is resident on the GPU. Each output element is a direct
     * lookup, not matrix multiplication or a transformer forward pass.
     */
    CUDA_STEP(cudaMalloc((void **)&device_weights, weight_bytes));
    CUDA_STEP(cudaMalloc((void **)&device_ids, id_bytes));
    CUDA_STEP(cudaMalloc((void **)&device_rows, output_bytes));
    CUDA_STEP(cudaMemcpy(device_weights, weights, weight_bytes, cudaMemcpyHostToDevice));
    CUDA_STEP(cudaMemcpy(device_ids, token_ids, id_bytes, cudaMemcpyHostToDevice));

    if (!gpu_embeddings_device(device_weights, device_ids, token_count, device_rows, error))
    {
        goto cleanup;
    }

    CUDA_STEP(cudaMemcpy(host_rows, device_rows, output_bytes, cudaMemcpyDeviceToHost));
    success = true;

cleanup:
    /* Preserve the original failure while still releasing every owned buffer. */
    cudaError_t cleanup_status = cudaSuccess;

    if (device_rows != NULL)
    {
        cleanup_status = cudaFree(device_rows);

        if (success && !cuda_step(cleanup_status, "free output", error))
        {
            success = false;
        }
    }

    if (device_ids != NULL)
    {
        cleanup_status = cudaFree(device_ids);

        if (success && !cuda_step(cleanup_status, "free token IDs", error))
        {
            success = false;
        }
    }

    if (device_weights != NULL)
    {
        cleanup_status = cudaFree(device_weights);

        if (success && !cuda_step(cleanup_status, "free weights", error))
        {
            success = false;
        }
    }

    if (success)
    {
        *rows = host_rows;
    }
    else
    {
        free(host_rows);
    }
#undef CUDA_STEP
    return success;
}

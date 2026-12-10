#include "etw.h"
#include "constants.h"

#include <windows.h>
#include <winmeta.h>
#include <TraceLoggingProvider.h>

TRACELOGGING_DEFINE_PROVIDER(engine_provider, "TokenTrail.Engine",
                             (0x0960522d, 0x9e8e, 0x42e7, 0x83, 0xba, 0x55, 0xc2, 0xfb, 0xda, 0x2a, 0xba));

/* Detailed consumers also receive lifecycle metadata for the same activity. */
#define LOAD_EVENT(name, ...)                                                                                          \
    TraceLoggingWriteActivity(engine_provider, name, &load_activity, NULL, TraceLoggingKeyword(0x1),                   \
                              TraceLoggingLevel(WINEVENT_LEVEL_INFO), __VA_ARGS__)
#define GENERATION_EVENT(name, ...)                                                                                    \
    TraceLoggingWriteActivity(engine_provider, name, &generation_activity, requesting ? &request_activity : NULL,      \
                              TraceLoggingKeyword(0x6), TraceLoggingLevel(WINEVENT_LEVEL_INFO), __VA_ARGS__)
#define TOKEN_EVENT(name, ...)                                                                                         \
    TraceLoggingWriteActivity(engine_provider, name, &generation_activity, requesting ? &request_activity : NULL,      \
                              TraceLoggingKeyword(0x4), TraceLoggingLevel(WINEVENT_LEVEL_VERBOSE), __VA_ARGS__)

static bool registered;
static const char *execution_dtype = "FP32";
static size_t execution_scalar_bytes = sizeof(float);

void engine_etw_set_precision(bool bf16)
{
    execution_dtype = bf16 ? "BF16" : "FP32";
    execution_scalar_bytes = bf16 ? BF16_ELEMENT_BYTES : sizeof(float);
}

static __declspec(thread) GUID request_activity;
static __declspec(thread) bool requesting;
static __declspec(thread) LARGE_INTEGER request_started;
static __declspec(thread) uint64_t request_bytes;
static __declspec(thread) uint64_t response_bytes;
static __declspec(thread) bool response_complete;
static __declspec(thread) GUID load_activity;
static __declspec(thread) bool loading;
static __declspec(thread) uint64_t allocated_weight_bytes;
static __declspec(thread) GUID generation_activity;
static __declspec(thread) bool generating;
static __declspec(thread) bool generation_details;
static __declspec(thread) LARGE_INTEGER generation_started;
static __declspec(thread) LARGE_INTEGER phase_started;
static __declspec(thread) LARGE_INTEGER sampling_started;
static __declspec(thread) LARGE_INTEGER thinking_started;
static __declspec(thread) bool phase_prefill;
static __declspec(thread) int phase_count;
static __declspec(thread) int phase_output_index;
static __declspec(thread) double prefill_ms;
static __declspec(thread) double decode_ms;
static __declspec(thread) int decode_steps;
static __declspec(thread) double first_token_ms;
static __declspec(thread) int sampling_index;
static __declspec(thread) int sampling_position;
static __declspec(thread) bool sampling_forced;
static __declspec(thread) int cache_prompt_tokens;
static __declspec(thread) int cache_committed_tokens;
static __declspec(thread) unsigned int cache_text_bytes;
static __declspec(thread) int cache_reused_tokens;
static __declspec(thread) bool deciding, decision_question_active;
static __declspec(thread) GUID decision_activity, decision_question_activity;
static __declspec(thread) LARGE_INTEGER decision_started, decision_question_started, decision_scoring_started;
static __declspec(thread) int decision_question_index;

static double elapsed_ms(LARGE_INTEGER started)
{
    LARGE_INTEGER now, frequency;
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&frequency);

    return (double)(now.QuadPart - started.QuadPart) * 1000.0 / (double)frequency.QuadPart;
}

static uint64_t cache_bytes(int tokens)
{
    return (uint64_t)tokens * MODEL_LAYER_COUNT * MODEL_KV_HEAD_COUNT * MODEL_HEAD_DIMENSION * 2 *
           execution_scalar_bytes;
}

void engine_etw_initialize(void)
{
    registered = TraceLoggingRegister(engine_provider) == ERROR_SUCCESS;
}

void engine_etw_shutdown(void)
{
    if (registered)
    {
        TraceLoggingUnregister(engine_provider);
        registered = false;
    }
}

bool engine_etw_http_begin(const char *method, const char *path, int64_t content_length)
{
    if (requesting || !registered || !TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0xE) ||
        EventActivityIdControl(EVENT_ACTIVITY_CTRL_CREATE_ID, &request_activity) != ERROR_SUCCESS)
    {
        return false;
    }

    requesting = true;
    request_bytes = 0;
    response_bytes = 0;
    response_complete = false;
    QueryPerformanceCounter(&request_started);
    TraceLoggingWriteActivity(engine_provider, "HttpRequestStart", &request_activity, NULL, TraceLoggingKeyword(0x8),
                              TraceLoggingLevel(WINEVENT_LEVEL_INFO), TraceLoggingOpcode(WINEVENT_OPCODE_START),
                              TraceLoggingString(method == NULL ? "UNKNOWN" : method, "Method"),
                              TraceLoggingString(path == NULL ? "-" : path, "Path"),
                              TraceLoggingInt64(content_length, "ContentLength"));
    return true;
}

void engine_etw_http_read(size_t bytes)
{
    if (requesting)
    {
        request_bytes += bytes;
    }
}

void engine_etw_http_response(size_t bytes, bool complete)
{
    if (!requesting)
    {
        return;
    }

    response_bytes += bytes;
    response_complete = complete;
}

void engine_etw_http_end(int status)
{
    if (!requesting)
    {
        return;
    }

    TraceLoggingWriteActivity(
        engine_provider, "HttpRequestStop", &request_activity, NULL, TraceLoggingKeyword(0x8),
        TraceLoggingLevel(WINEVENT_LEVEL_INFO), TraceLoggingOpcode(WINEVENT_OPCODE_STOP),
        TraceLoggingInt32(status, "StatusCode"), TraceLoggingFloat64(elapsed_ms(request_started), "ElapsedMs"),
        TraceLoggingUInt64(request_bytes, "RequestBytes"), TraceLoggingUInt64(response_bytes, "ResponseBytes"),
        TraceLoggingBool(response_complete, "ResponseComplete"),
        TraceLoggingString(status == 499        ? "client_disconnected"
                           : !response_complete ? "response_incomplete"
                           : status >= 500      ? "server_error"
                           : status >= 400      ? "http_error"
                                                : "completed",
                           "Outcome"));
    requesting = false;
}

bool engine_etw_token_text_enabled(void)
{
    return generating && TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x10) != 0;
}

void engine_etw_token_bytes(int output_index, int token, bool selected, const unsigned char *bytes, size_t length)
{
    if (!engine_etw_token_text_enabled())
    {
        return;
    }

    const unsigned int captured = (unsigned int)(length > 512 ? 512 : length);
    TraceLoggingWriteActivity(engine_provider, "TokenText", &generation_activity, requesting ? &request_activity : NULL,
                              TraceLoggingKeyword(0x10), TraceLoggingLevel(WINEVENT_LEVEL_VERBOSE),
                              TraceLoggingInt32(output_index, "OutputIndex"), TraceLoggingInt32(token, "TokenId"),
                              TraceLoggingBool(selected, "Selected"), TraceLoggingBinary(bytes, captured, "Bytes"),
                              TraceLoggingBool(length > captured, "Truncated"));
}

void engine_etw_load_begin(int capacity, const char *weights_path, const char *weights_native_path)
{
    loading = registered && EventActivityIdControl(EVENT_ACTIVITY_CTRL_CREATE_ID, &load_activity) == ERROR_SUCCESS;
    allocated_weight_bytes = 0;

    if (!loading)
    {
        return;
    }

    LOAD_EVENT("ModelLoadStart", TraceLoggingOpcode(WINEVENT_OPCODE_START), TraceLoggingString(MODEL_ID, "Model"),
               TraceLoggingString(MODEL_REVISION, "Revision"), TraceLoggingInt32(capacity, "CacheCapacity"),
               TraceLoggingString(execution_dtype, "ExecutionDtype"),
               TraceLoggingUtf8String(weights_path, "WeightsPath"),
               TraceLoggingUtf8String(weights_native_path, "WeightsNativePath"));
}

void engine_etw_load_end(bool success, const char *error)
{
    if (!loading)
    {
        return;
    }

    LOAD_EVENT("ModelLoadStop", TraceLoggingOpcode(WINEVENT_OPCODE_STOP), TraceLoggingBool(success, "Success"),
               TraceLoggingString(success ? "" : error, "Error"),
               TraceLoggingUInt64(allocated_weight_bytes, "AllocatedWeightBytes"));
    loading = false;
}

void engine_etw_tensor_read_begin(const char *name, int rank, const uint64_t *shape, size_t elements)
{
    if (!loading)
    {
        return;
    }

    LOAD_EVENT("TensorReadStart", TraceLoggingString(name, "TensorName"), TraceLoggingUInt32((uint32_t)rank, "Rank"),
               TraceLoggingUInt64(shape[0], "Dimension0"), TraceLoggingUInt64(rank == 2 ? shape[1] : 0, "Dimension1"),
               TraceLoggingString("BF16", "SourceDtype"), TraceLoggingString(execution_dtype, "DestinationDtype"),
               TraceLoggingUInt64((uint64_t)elements * BF16_ELEMENT_BYTES, "SourceBytes"),
               TraceLoggingUInt64((uint64_t)elements * execution_scalar_bytes, "DestinationBytes"));
}

void engine_etw_tensor_read_end(const char *name, bool success, const char *error)
{
    if (!loading)
    {
        return;
    }

    LOAD_EVENT("TensorReadStop", TraceLoggingString(name, "TensorName"), TraceLoggingBool(success, "Success"),
               TraceLoggingString(success ? "" : error, "Error"));
}

void engine_etw_tensor_allocated(const char *name, size_t bytes)
{
    if (!loading)
    {
        return;
    }

    allocated_weight_bytes += bytes;
    LOAD_EVENT("TensorGpuAllocated", TraceLoggingString(name, "TensorName"),
               TraceLoggingString(execution_dtype, "Dtype"), TraceLoggingUInt64((uint64_t)bytes, "Bytes"));
}

void engine_etw_tensor_allocation_failed(const char *name, size_t bytes, int status)
{
    if (!loading)
    {
        return;
    }

    LOAD_EVENT("TensorGpuAllocationFailed", TraceLoggingString(name, "TensorName"),
               TraceLoggingUInt64((uint64_t)bytes, "RequestedBytes"), TraceLoggingInt32(status, "CudaStatus"));
}

void engine_etw_tensor_copy_begin(const char *name, size_t bytes)
{
    if (!loading)
    {
        return;
    }

    LOAD_EVENT("TensorCopyStart", TraceLoggingString(name, "TensorName"), TraceLoggingString("HtoD", "Direction"),
               TraceLoggingString(execution_dtype, "Dtype"), TraceLoggingUInt64((uint64_t)bytes, "Bytes"));
}

void engine_etw_tensor_copy_end(const char *name, size_t bytes, int status)
{
    if (!loading)
    {
        return;
    }

    LOAD_EVENT("TensorCopyStop", TraceLoggingString(name, "TensorName"), TraceLoggingUInt64((uint64_t)bytes, "Bytes"),
               TraceLoggingBool(status == 0, "Success"), TraceLoggingInt32(status, "CudaStatus"));
}

void engine_etw_generation_begin(int prompt_tokens, int max_tokens, int max_reasoning_tokens, bool thinking,
                                 const SamplingSettings *sampling, uint32_t seed, bool inspect_logits, bool inspect_kv)
{
    generating = registered && TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x6) &&
                 EventActivityIdControl(EVENT_ACTIVITY_CTRL_CREATE_ID, &generation_activity) == ERROR_SUCCESS;
    if (!generating)
    {
        return;
    }

    cache_prompt_tokens = prompt_tokens;
    cache_committed_tokens = 0;
    cache_text_bytes = 0;
    cache_reused_tokens = 0;
    generation_details = TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x4) != 0;
    prefill_ms = 0;
    decode_ms = 0;
    decode_steps = 0;
    first_token_ms = -1;
    QueryPerformanceCounter(&generation_started);
    GENERATION_EVENT(
        "GenerationStart", TraceLoggingOpcode(WINEVENT_OPCODE_START), TraceLoggingString(MODEL_ID, "Model"),
        TraceLoggingString(MODEL_REVISION, "Revision"), TraceLoggingString(execution_dtype, "ExecutionDtype"),
        TraceLoggingInt32(prompt_tokens, "PromptTokens"), TraceLoggingInt32(max_tokens, "MaxTokens"),
        TraceLoggingInt32(max_reasoning_tokens, "MaxReasoningTokens"), TraceLoggingBool(thinking, "EnableThinking"),
        TraceLoggingFloat64(sampling->temperature, "Temperature"), TraceLoggingInt32(sampling->top_k, "TopK"),
        TraceLoggingFloat64(sampling->top_p, "TopP"), TraceLoggingUInt32(seed, "Seed"),
        TraceLoggingString("SplitMix64", "RandomAlgorithm"),
        TraceLoggingString("temperature,top_k,top_p", "SamplingOrder"),
        TraceLoggingBool(inspect_logits, "InspectPromptLogits"), TraceLoggingBool(inspect_kv, "InspectKvCache"),
        TraceLoggingInt32(MODEL_VOCABULARY_SIZE, "VocabularySize"), TraceLoggingInt32(MODEL_LAYER_COUNT, "Layers"),
        TraceLoggingInt32(MODEL_QUERY_HEAD_COUNT, "QueryHeads"), TraceLoggingInt32(MODEL_KV_HEAD_COUNT, "KvHeads"),
        TraceLoggingInt32(MODEL_HEAD_DIMENSION, "HeadDimension"),
        TraceLoggingUInt64(cache_bytes(1), "KvBytesPerToken"));
}

void engine_etw_generation_end(bool success, bool cancelled, const char *error, int output_tokens, int reasoning_tokens,
                               const char *finish_reason, int cache_tokens)
{
    if (!generating)
    {
        return;
    }

    double duration = elapsed_ms(generation_started);
    GENERATION_EVENT(
        "GenerationStop", TraceLoggingOpcode(WINEVENT_OPCODE_STOP), TraceLoggingBool(success, "Success"),
        TraceLoggingBool(cancelled, "Cancelled"), TraceLoggingString(success ? "" : error, "Error"),
        TraceLoggingString(!success ? (cancelled ? "cancelled" : "error") : finish_reason, "FinishReason"),
        TraceLoggingInt32(output_tokens, "CompletionTokens"), TraceLoggingInt32(reasoning_tokens, "ReasoningTokens"),
        TraceLoggingInt32(cache_tokens, "CacheTokens"), TraceLoggingInt32(cache_reused_tokens, "PrefixReusedTokens"),
        TraceLoggingUInt64(cache_bytes(cache_tokens), "InitializedKvBytes"),
        TraceLoggingBool(first_token_ms >= 0, "FirstTokenAvailable"),
        TraceLoggingFloat64(first_token_ms >= 0 ? first_token_ms : 0, "TimeToFirstTokenMs"),
        TraceLoggingFloat64(prefill_ms, "PrefillElapsedMs"), TraceLoggingInt32(decode_steps, "DecodeSteps"),
        TraceLoggingFloat64(decode_ms, "DecodeElapsedMs"),
        TraceLoggingFloat64(decode_ms > 0 ? decode_steps * 1000.0 / decode_ms : 0, "DecodeTokensPerSecond"),
        TraceLoggingFloat64(duration, "ElapsedMs"),
        TraceLoggingFloat64(duration > 0 ? output_tokens * 1000.0 / duration : 0, "OutputTokensPerSecond"));
    generating = false;
}

void engine_etw_thinking_begin(int output_index, int max_tokens, int max_reasoning_tokens)
{
    if (!generating)
    {
        return;
    }

    QueryPerformanceCounter(&thinking_started);
    GENERATION_EVENT("ThinkingStart", TraceLoggingInt32(output_index, "OutputIndex"),
                     TraceLoggingInt32(MODEL_THINK_TOKEN_ID, "TokenId"), TraceLoggingInt32(max_tokens, "MaxTokens"),
                     TraceLoggingInt32(max_reasoning_tokens, "MaxReasoningTokens"),
                     TraceLoggingBool(true, "IncludesMarkers"), TraceLoggingInt32(1, "ReasoningTokens"));
}

void engine_etw_thinking_token(int output_index, int token, int reasoning_tokens, bool forced)
{
    if (!engine_etw_generation_details_enabled())
    {
        return;
    }

    TOKEN_EVENT("ThinkingToken", TraceLoggingInt32(output_index, "OutputIndex"), TraceLoggingInt32(token, "TokenId"),
                TraceLoggingInt32(reasoning_tokens, "ReasoningTokens"),
                TraceLoggingString(token == MODEL_THINK_TOKEN_ID       ? "start"
                                   : token == MODEL_THINK_END_TOKEN_ID ? "end"
                                                                       : "content",
                                   "Kind"),
                TraceLoggingBool(forced, "Forced"));
}

void engine_etw_thinking_budget(int output_index, int reasoning_tokens, int max_reasoning_tokens)
{
    if (!generating)
    {
        return;
    }

    GENERATION_EVENT("ThinkingBudgetReached", TraceLoggingInt32(output_index, "OutputIndex"),
                     TraceLoggingInt32(reasoning_tokens, "ReasoningTokens"),
                     TraceLoggingInt32(max_reasoning_tokens, "MaxReasoningTokens"),
                     TraceLoggingInt32(MODEL_THINK_END_TOKEN_ID, "ForcedTokenId"),
                     TraceLoggingBool(true, "ClosingSlotReserved"));
}

void engine_etw_thinking_end(int output_index, int token, int reasoning_tokens, const char *reason, bool completed)
{
    if (!generating)
    {
        return;
    }

    GENERATION_EVENT("ThinkingStop", TraceLoggingInt32(output_index, "OutputIndex"),
                     TraceLoggingInt32(token, "TokenId"), TraceLoggingInt32(reasoning_tokens, "ReasoningTokens"),
                     TraceLoggingString(reason, "Reason"), TraceLoggingBool(completed, "Completed"),
                     TraceLoggingFloat64(elapsed_ms(thinking_started), "ElapsedMs"));
}

bool engine_etw_generation_details_enabled(void)
{
    return generating && generation_details;
}

void engine_etw_phase_begin(bool prefill, int output_index, int input_token, int first, int count)
{
    if (!generating)
    {
        return;
    }

    phase_prefill = prefill;
    phase_count = count;
    phase_output_index = output_index;
    QueryPerformanceCounter(&phase_started);

    if (prefill)
    {
        GENERATION_EVENT("PrefillStart", TraceLoggingInt32(first, "FirstPosition"),
                         TraceLoggingInt32(count, "InputTokens"),
                         TraceLoggingInt32(first + count, "PredictionPosition"));
    }
    else
    {
        GENERATION_EVENT("DecodeStart", TraceLoggingInt32(output_index, "OutputIndex"),
                         TraceLoggingInt32(input_token, "InputTokenId"), TraceLoggingInt32(first, "InputPosition"),
                         TraceLoggingInt32(first + count, "PredictionPosition"),
                         TraceLoggingInt32(first, "CacheTokensBefore"));
    }
}

void engine_etw_phase_end(bool success, const char *error, int cache_tokens)
{
    if (!generating)
    {
        return;
    }

    double duration = elapsed_ms(phase_started);

    if (phase_prefill)
    {
        prefill_ms += duration;
        GENERATION_EVENT(
            "PrefillStop", TraceLoggingBool(success, "Success"), TraceLoggingString(success ? "" : error, "Error"),
            TraceLoggingInt32(cache_tokens, "CacheTokens"), TraceLoggingInt32(cache_reused_tokens, "ReusedTokens"),
            TraceLoggingInt32(phase_count - cache_reused_tokens, "ComputedTokens"),
            TraceLoggingUInt64(cache_bytes(cache_tokens), "InitializedKvBytes"),
            TraceLoggingFloat64(duration, "ElapsedMs"),
            TraceLoggingFloat64(success && duration > 0 ? (phase_count - cache_reused_tokens) * 1000.0 / duration : 0,
                                "InputTokensPerSecond"));
    }
    else
    {
        decode_ms += duration;

        if (success)
        {
            ++decode_steps;
        }

        GENERATION_EVENT("DecodeStop", TraceLoggingInt32(phase_output_index, "OutputIndex"),
                         TraceLoggingBool(success, "Success"), TraceLoggingString(success ? "" : error, "Error"),
                         TraceLoggingInt32(cache_tokens, "CacheTokens"),
                         TraceLoggingUInt64(cache_bytes(cache_tokens), "InitializedKvBytes"),
                         TraceLoggingFloat64(duration, "ElapsedMs"));
    }
}

void engine_etw_token_selected(int output_index)
{
    if (generating && output_index == 0)
    {
        first_token_ms = elapsed_ms(generation_started);
    }
}

void engine_etw_sampling_begin(int output_index, int position, bool forced)
{
    if (!engine_etw_generation_details_enabled())
    {
        return;
    }

    sampling_index = output_index;
    sampling_position = position;
    sampling_forced = forced;
    QueryPerformanceCounter(&sampling_started);
    TOKEN_EVENT("SamplingStart", TraceLoggingInt32(output_index, "OutputIndex"),
                TraceLoggingInt32(position, "PredictionPosition"), TraceLoggingBool(forced, "Forced"));
}

void engine_etw_sampling_end(bool success, int token, float raw_logit, double raw_probability,
                             const SamplerDiagnostics *diagnostics, const char *error)
{
    if (!engine_etw_generation_details_enabled())
    {
        return;
    }

    const SamplerDiagnostics empty = {0};
    const SamplerDiagnostics *sample = diagnostics == NULL ? &empty : diagnostics;
    TOKEN_EVENT(
        "SamplingStop", TraceLoggingBool(success, "Success"), TraceLoggingString(success ? "" : error, "Error"),
        TraceLoggingInt32(sampling_index, "OutputIndex"), TraceLoggingInt32(sampling_position, "PredictionPosition"),
        TraceLoggingInt32(token, "SelectedTokenId"), TraceLoggingFloat32(raw_logit, "RawLogit"),
        TraceLoggingFloat64(raw_probability, "RawProbability"), TraceLoggingBool(sampling_forced, "Forced"),
        TraceLoggingString(sampling_forced ? "reasoning_budget" : "sampler", "SelectionSource"),
        TraceLoggingBool(diagnostics != NULL, "SamplerApplied"),
        TraceLoggingFloat64(sample->selected_probability, "SamplingProbability"),
        TraceLoggingFloat64(success && sampling_forced ? 1 : sample->selected_probability, "SelectionProbability"),
        TraceLoggingBool(sample->random_draw, "RandomDraw"),
        TraceLoggingUInt64(sample->state_before, "RandomStateBefore"),
        TraceLoggingUInt64(sample->state_after, "RandomStateAfter"),
        TraceLoggingFloat64(sample->uniform, "UniformDraw"), TraceLoggingInt32(sample->top_k_count, "AfterTopK"),
        TraceLoggingInt32(sample->top_p_count, "AfterTopP"),
        TraceLoggingFloat64(sample->retained_mass, "TopPRetainedMass"),
        TraceLoggingFloat64(sample->entropy, "SamplingEntropyNats"),
        TraceLoggingFloat64(elapsed_ms(sampling_started), "ElapsedMs"));
}

void engine_etw_token_candidate(int rank, int token, float raw_logit, double raw_probability,
                                double sampling_probability, bool selected)
{
    if (!engine_etw_generation_details_enabled())
    {
        return;
    }

    TOKEN_EVENT("TokenCandidate", TraceLoggingInt32(sampling_index, "OutputIndex"),
                TraceLoggingInt32(sampling_position, "PredictionPosition"), TraceLoggingInt32(rank, "Rank"),
                TraceLoggingInt32(token, "TokenId"), TraceLoggingFloat32(raw_logit, "RawLogit"),
                TraceLoggingFloat64(raw_probability, "RawProbability"),
                TraceLoggingFloat64(sampling_probability, "SamplingProbability"),
                TraceLoggingBool(!sampling_forced, "SamplerApplied"), TraceLoggingBool(selected, "Selected"));
}

void engine_etw_prompt(const char *text, size_t length)
{
    if (!generating || text == NULL || !TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x20))
    {
        return;
    }

    const unsigned int captured = (unsigned int)(length > 262144 ? 262144 : length);
    unsigned int offset = 0;
    do
    {
        unsigned int count = captured - offset;

        if (count > 4096)
        {
            count = 4096;
        }

        TraceLoggingWriteActivity(
            engine_provider, "PromptChunk", &generation_activity, requesting ? &request_activity : NULL,
            TraceLoggingKeyword(0x20), TraceLoggingLevel(WINEVENT_LEVEL_INFO),
            TraceLoggingUInt64((uint64_t)length, "OriginalBytes"), TraceLoggingUInt32(captured, "CapturedBytes"),
            TraceLoggingUInt32(offset, "Offset"), TraceLoggingBinary(text + offset, count, "Bytes"),
            TraceLoggingBool(length > captured, "Truncated"));
        offset += count;
    } while (offset < captured);
}

#define HEAD_EVENT(name, ...)                                                                                          \
    TraceLoggingWriteActivity(engine_provider, name, &head_activity, requesting ? &request_activity : NULL,            \
                              TraceLoggingKeyword(0x6), TraceLoggingLevel(WINEVENT_LEVEL_INFO), __VA_ARGS__)

static __declspec(thread) GUID head_activity;
static __declspec(thread) bool heading;
static __declspec(thread) bool head_embedding;
static __declspec(thread) bool head_applied;
static __declspec(thread) bool head_cache_available;
static __declspec(thread) int head_input_tokens;
static __declspec(thread) int head_cache_tokens;
static __declspec(thread) LARGE_INTEGER head_started;
static __declspec(thread) LARGE_INTEGER head_stage_started;
static __declspec(thread) double head_prefill_ms;
static __declspec(thread) double head_apply_ms;
static __declspec(thread) double head_source_norm;
static __declspec(thread) double head_scalar;

void engine_etw_head_begin(bool embedding, size_t input_bytes, int input_tokens, int last_token,
                           uint64_t initialization_seed)
{
    heading = registered && TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x6) &&
              EventActivityIdControl(EVENT_ACTIVITY_CTRL_CREATE_ID, &head_activity) == ERROR_SUCCESS;
    if (!heading)
    {
        return;
    }

    cache_prompt_tokens = input_tokens;
    cache_committed_tokens = 0;
    cache_text_bytes = 0;
    cache_reused_tokens = 0;
    head_embedding = embedding;
    head_applied = false;
    head_cache_available = false;
    head_input_tokens = input_tokens;
    head_cache_tokens = 0;
    head_prefill_ms = head_apply_ms = head_source_norm = head_scalar = 0;
    QueryPerformanceCounter(&head_started);
    HEAD_EVENT("TextHeadStart", TraceLoggingOpcode(WINEVENT_OPCODE_START),
               TraceLoggingString(embedding ? "embedding" : "score", "HeadKind"),
               TraceLoggingString(embedding ? "last_token_l2" : "linear_demo", "HeadName"),
               TraceLoggingString(MODEL_ID, "Model"), TraceLoggingString(MODEL_REVISION, "Revision"),
               TraceLoggingString(execution_dtype, "ExecutionDtype"), TraceLoggingString("FP64", "OutputDtype"),
               TraceLoggingUInt64((uint64_t)input_bytes, "InputBytes"), TraceLoggingInt32(input_tokens, "InputTokens"),
               TraceLoggingInt32(MODEL_HIDDEN_SIZE, "InputDimensions"),
               TraceLoggingInt32(embedding ? MODEL_HIDDEN_SIZE : 1, "OutputDimensions"),
               TraceLoggingInt32(input_tokens - 1, "TokenIndex"), TraceLoggingInt32(last_token, "TokenId"),
               TraceLoggingString("final_rms_norm", "Source"), TraceLoggingString("last_token", "Pooling"),
               TraceLoggingString(embedding ? "l2" : "none", "Normalization"), TraceLoggingBool(false, "Trained"),
               TraceLoggingBool(!embedding, "InitializationSeedAvailable"),
               TraceLoggingUInt64(embedding ? 0 : initialization_seed, "InitializationSeed"),
               TraceLoggingString(embedding ? "none" : "splitmix64_uniform_f32", "WeightInitialization"),
               TraceLoggingFloat64(embedding ? 0 : 1.0 / 32.0, "WeightScale"), TraceLoggingFloat64(0, "Bias"),
               TraceLoggingBool(false, "SamplerApplied"), TraceLoggingBool(false, "VocabularyProjectionApplied"),
               TraceLoggingUInt64(cache_bytes(1), "KvBytesPerToken"),
               TraceLoggingString(embedding ? "Experimental contextual embedding; not trained for semantic retrieval."
                                            : "Untrained deterministic demo head; not a reward model or probability.",
                                  "Warning"));
}

void engine_etw_head_input(const char *text, size_t length)
{
    if (!heading || text == NULL || !TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x20))
    {
        return;
    }

    const unsigned int captured = (unsigned int)(length > 262144 ? 262144 : length);
    unsigned int offset = 0;
    do
    {
        unsigned int count = captured - offset;

        if (count > 4096)
        {
            count = 4096;
        }

        TraceLoggingWriteActivity(
            engine_provider, "TextHeadInputChunk", &head_activity, requesting ? &request_activity : NULL,
            TraceLoggingKeyword(0x20), TraceLoggingLevel(WINEVENT_LEVEL_INFO),
            TraceLoggingUInt64((uint64_t)length, "OriginalBytes"), TraceLoggingUInt32(captured, "CapturedBytes"),
            TraceLoggingUInt32(offset, "Offset"), TraceLoggingBinary(text + offset, count, "Bytes"),
            TraceLoggingBool(length > captured, "Truncated"));
        offset += count;
    } while (offset < captured);
}

void engine_etw_head_prefill_begin(void)
{
    if (!heading)
    {
        return;
    }

    QueryPerformanceCounter(&head_stage_started);
    HEAD_EVENT("TextHeadPrefillStart", TraceLoggingInt32(head_input_tokens, "InputTokens"),
               TraceLoggingInt32(0, "FirstPosition"), TraceLoggingBool(false, "ResetCache"));
}

void engine_etw_head_prefill_end(bool success, const char *error, int cache_tokens)
{
    if (!heading)
    {
        return;
    }

    head_prefill_ms = elapsed_ms(head_stage_started);
    head_cache_tokens = cache_tokens;
    head_cache_available = success;
    HEAD_EVENT(
        "TextHeadPrefillStop", TraceLoggingBool(success, "Success"), TraceLoggingString(success ? "" : error, "Error"),
        TraceLoggingBool(head_cache_available, "CacheTokensAvailable"), TraceLoggingInt32(cache_tokens, "CacheTokens"),
        TraceLoggingInt32(cache_reused_tokens, "ReusedTokens"),
        TraceLoggingInt32(head_input_tokens - cache_reused_tokens, "ComputedTokens"),
        TraceLoggingUInt64(cache_bytes(cache_tokens), "InitializedKvBytes"),
        TraceLoggingFloat64(head_prefill_ms, "ElapsedMs"),
        TraceLoggingFloat64(
            success && head_prefill_ms > 0 ? (head_input_tokens - cache_reused_tokens) * 1000.0 / head_prefill_ms : 0,
            "InputTokensPerSecond"));
}

void engine_etw_head_apply_begin(void)
{
    if (!heading)
    {
        return;
    }

    QueryPerformanceCounter(&head_stage_started);
    HEAD_EVENT("TextHeadApplyStart",
               TraceLoggingString(head_embedding ? "l2_normalization" : "linear_projection", "Operation"));
}

void engine_etw_head_apply_end(bool success, const char *error, double source_norm, double scalar)
{
    if (!heading)
    {
        return;
    }

    head_apply_ms = elapsed_ms(head_stage_started);
    head_applied = success;
    head_source_norm = success ? source_norm : 0;
    head_scalar = success && !head_embedding ? scalar : 0;
    HEAD_EVENT("TextHeadApplyStop", TraceLoggingBool(success, "Success"),
               TraceLoggingString(success ? "" : error, "Error"), TraceLoggingFloat64(head_apply_ms, "ElapsedMs"),
               TraceLoggingBool(success, "SourceNormAvailable"), TraceLoggingFloat64(head_source_norm, "SourceL2Norm"),
               TraceLoggingBool(success && !head_embedding, "ScalarAvailable"),
               TraceLoggingFloat64(head_scalar, "Scalar"));
}

void engine_etw_head_output(const double *values, int count)
{
    if (!heading || !head_applied || values == NULL || count != (head_embedding ? MODEL_HIDDEN_SIZE : 1) ||
        !TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x4))
    {
        return;
    }

    for (int offset = 0; offset < count; offset += 256)
    {
        int size = count - offset;

        if (size > 256)
        {
            size = 256;
        }

        TraceLoggingWriteActivity(engine_provider, "TextHeadOutputChunk", &head_activity,
                                  requesting ? &request_activity : NULL, TraceLoggingKeyword(0x4),
                                  TraceLoggingLevel(WINEVENT_LEVEL_VERBOSE),
                                  TraceLoggingInt32(count, "OutputDimensions"), TraceLoggingInt32(offset, "Offset"),
                                  TraceLoggingInt32(size, "Count"), TraceLoggingString("float64_le", "Dtype"),
                                  TraceLoggingBinary(values + offset, (unsigned int)size * sizeof(double), "Values"));
    }
}

void engine_etw_head_end(bool success, const char *error)
{
    if (!heading)
    {
        return;
    }

    HEAD_EVENT(
        "TextHeadStop", TraceLoggingOpcode(WINEVENT_OPCODE_STOP), TraceLoggingBool(success, "Success"),
        TraceLoggingString(success ? "" : error, "Error"), TraceLoggingFloat64(elapsed_ms(head_started), "ElapsedMs"),
        TraceLoggingFloat64(head_prefill_ms, "PrefillElapsedMs"), TraceLoggingFloat64(head_apply_ms, "ApplyElapsedMs"),
        TraceLoggingBool(head_cache_available, "CacheTokensAvailable"),
        TraceLoggingInt32(head_cache_tokens, "CacheTokens"),
        TraceLoggingInt32(cache_reused_tokens, "PrefixReusedTokens"),
        TraceLoggingUInt64(cache_bytes(head_cache_tokens), "InitializedKvBytes"),
        TraceLoggingBool(head_applied, "SourceNormAvailable"), TraceLoggingFloat64(head_source_norm, "SourceL2Norm"),
        TraceLoggingBool(success && head_applied && !head_embedding, "ScalarAvailable"),
        TraceLoggingFloat64(success ? head_scalar : 0, "Scalar"));
    heading = false;
}

#define CACHE_EVENT(name, keyword, level, ...)                                                                         \
    TraceLoggingWriteActivity(engine_provider, name,                                                                   \
                              decision_question_active ? &decision_question_activity                                   \
                              : heading                ? &head_activity                                                \
                                                       : &generation_activity,                                         \
                              requesting ? &request_activity : NULL, TraceLoggingKeyword(keyword),                     \
                              TraceLoggingLevel(level), __VA_ARGS__)

static bool cache_details_enabled(void)
{
    return (generating || heading || decision_question_active) &&
           TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x4) != 0;
}

void engine_etw_cache_reuse(int previous_tokens, int reused_tokens)
{
    if (!(generating || heading || decision_question_active) || previous_tokens < 0 || reused_tokens < 0 ||
        reused_tokens > previous_tokens || reused_tokens > cache_prompt_tokens)
    {
        return;
    }

    cache_reused_tokens = reused_tokens;
    cache_committed_tokens = reused_tokens;
    CACHE_EVENT(
        "KvCachePrefixReuse", 0x6, WINEVENT_LEVEL_INFO,
        TraceLoggingInt32(decision_question_active ? decision_question_index : -1, "DecisionQuestionIndex"),
        TraceLoggingInt32(cache_prompt_tokens, "PromptTokens"),
        TraceLoggingInt32(previous_tokens, "PreviousCacheTokens"), TraceLoggingInt32(reused_tokens, "ReusedTokens"),
        TraceLoggingInt32(cache_prompt_tokens - reused_tokens, "ComputedTokens"),
        TraceLoggingInt32(previous_tokens - reused_tokens, "DiscardedTokens"), TraceLoggingInt32(0, "FirstPosition"),
        TraceLoggingString(reused_tokens == 0                     ? "miss"
                           : reused_tokens == cache_prompt_tokens ? "full"
                                                                  : "partial",
                           "Match"),
        TraceLoggingBool(reused_tokens > 0, "CrossRequestReuse"),
        TraceLoggingBool(reused_tokens == cache_prompt_tokens, "FinalHiddenReused"),
        TraceLoggingUInt64(cache_bytes(reused_tokens), "ReusedKvBytes"));
}

void engine_etw_cache_append(int first, const int *tokens, int count)
{
    if (!cache_details_enabled() || tokens == NULL || first < 0 || count < 1 || first > MODEL_POSITION_LIMIT - count)
    {
        return;
    }

    cache_committed_tokens = first + count;

    for (int index = 0; index < count; ++index)
    {
        int position = first + index;
        CACHE_EVENT("KvCacheEntryAdded", 0x4, WINEVENT_LEVEL_VERBOSE,
                    TraceLoggingInt32(decision_question_active ? decision_question_index : -1, "DecisionQuestionIndex"),
                    TraceLoggingInt32(position, "Position"), TraceLoggingInt32(tokens[index], "TokenId"),
                    TraceLoggingString(position < cache_prompt_tokens ? "prompt" : "generated", "Origin"),
                    TraceLoggingInt32(first, "AppendFirstPosition"), TraceLoggingInt32(count, "AppendTokenCount"),
                    TraceLoggingInt32(first, "CacheTokensBefore"), TraceLoggingInt32(first + count, "CacheTokensAfter"),
                    TraceLoggingInt32(MODEL_LAYER_COUNT, "Layers"), TraceLoggingString(execution_dtype, "Dtype"),
                    TraceLoggingUInt64(cache_bytes(1), "EntryBytes"));
    }

    for (int index = 0; index < count; ++index)
    {
        int position = first + index;
        int prompt = position + 1 < cache_prompt_tokens ? position + 1 : cache_prompt_tokens;
        int reused_prompt = first < cache_prompt_tokens ? first : cache_prompt_tokens;
        CACHE_EVENT(
            "KvCacheUsed", 0x4, WINEVENT_LEVEL_VERBOSE,
            TraceLoggingInt32(decision_question_active ? decision_question_index : -1, "DecisionQuestionIndex"),
            TraceLoggingInt32(position, "QueryPosition"), TraceLoggingInt32(tokens[index], "QueryTokenId"),
            TraceLoggingString(heading || decision_question_active || phase_prefill ? "prefill" : "decode", "Phase"),
            TraceLoggingInt32(0, "FirstPosition"), TraceLoggingInt32(position + 1, "TokenCount"),
            TraceLoggingInt32(prompt, "PromptTokenCount"),
            TraceLoggingInt32(position + 1 - prompt, "GeneratedTokenCount"),
            TraceLoggingInt32(first, "ReusedPrefixTokens"), TraceLoggingInt32(reused_prompt, "ReusedPromptTokens"),
            TraceLoggingInt32(cache_reused_tokens, "CrossRequestReusedTokens"),
            TraceLoggingInt32(index + 1, "NewSpanTokens"), TraceLoggingInt32(first, "AppendFirstPosition"),
            TraceLoggingInt32(count, "AppendTokenCount"), TraceLoggingInt32(first + count, "CacheTokensAfter"),
            TraceLoggingUInt64(cache_bytes(position + 1), "VisibleKvBytes"),
            TraceLoggingInt32(MODEL_LAYER_COUNT, "Layers"),
            TraceLoggingString("completed_append_all_layers", "Observation"),
            TraceLoggingBool(cache_reused_tokens > 0, "CrossRequestReuse"));
    }
}

bool engine_etw_cache_text_enabled(void)
{
    return cache_details_enabled() && cache_text_bytes < 262144 &&
           (TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x20) ||
            TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x10));
}

void engine_etw_cache_token_text(int position, int token, const unsigned char *bytes, size_t length)
{
    bool prompt = position < cache_prompt_tokens;

    if (!engine_etw_cache_text_enabled() || bytes == NULL || position < 0 || position >= cache_committed_tokens ||
        !(prompt ? TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x20)
                 : TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x10)))
    {
        return;
    }

    unsigned int remaining = 262144 - cache_text_bytes;
    unsigned int captured = (unsigned int)(length > remaining ? remaining : length);
    cache_text_bytes += captured;
    unsigned int offset = 0;
    do
    {
        unsigned int size = captured - offset;

        if (size > 4096)
        {
            size = 4096;
        }

        if (prompt)
        {
            CACHE_EVENT(
                "KvCachePromptTokenText", 0x20, WINEVENT_LEVEL_INFO,
                TraceLoggingInt32(decision_question_active ? decision_question_index : -1, "DecisionQuestionIndex"),
                TraceLoggingInt32(position, "Position"), TraceLoggingInt32(token, "TokenId"),
                TraceLoggingString("tokenizer_bytes_nfc", "Representation"),
                TraceLoggingUInt64((uint64_t)length, "OriginalBytes"), TraceLoggingUInt32(captured, "CapturedBytes"),
                TraceLoggingUInt32(offset, "Offset"), TraceLoggingBinary(bytes + offset, size, "Bytes"),
                TraceLoggingBool(length > captured, "Truncated"));
        }
        else
        {
            CACHE_EVENT(
                "KvCacheGeneratedTokenText", 0x10, WINEVENT_LEVEL_VERBOSE,
                TraceLoggingInt32(decision_question_active ? decision_question_index : -1, "DecisionQuestionIndex"),
                TraceLoggingInt32(position, "Position"), TraceLoggingInt32(token, "TokenId"),
                TraceLoggingString("tokenizer_bytes_nfc", "Representation"),
                TraceLoggingUInt64((uint64_t)length, "OriginalBytes"), TraceLoggingUInt32(captured, "CapturedBytes"),
                TraceLoggingUInt32(offset, "Offset"), TraceLoggingBinary(bytes + offset, size, "Bytes"),
                TraceLoggingBool(length > captured, "Truncated"));
        }

        offset += size;
    } while (offset < captured);
}

#define DECISION_EVENT(name, ...)                                                                                      \
    TraceLoggingWriteActivity(engine_provider, name,                                                                   \
                              decision_question_active ? &decision_question_activity : &decision_activity,             \
                              requesting ? &request_activity : NULL, TraceLoggingKeyword(0x6),                         \
                              TraceLoggingLevel(WINEVENT_LEVEL_INFO), __VA_ARGS__)

void engine_etw_decision_begin(int questions, size_t input_bytes)
{
    deciding = registered && TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x6) &&
               EventActivityIdControl(EVENT_ACTIVITY_CTRL_CREATE_ID, &decision_activity) == ERROR_SUCCESS;
    decision_question_active = false;

    if (!deciding)
    {
        return;
    }

    QueryPerformanceCounter(&decision_started);
    DECISION_EVENT("DecisionStart", TraceLoggingOpcode(WINEVENT_OPCODE_START), TraceLoggingString(MODEL_ID, "Model"),
                   TraceLoggingString(MODEL_REVISION, "Revision"), TraceLoggingInt32(questions, "Questions"),
                   TraceLoggingUInt64((uint64_t)input_bytes, "InputBytes"),
                   TraceLoggingString("constrained_single_token_lm", "Method"),
                   TraceLoggingString("A..Z; verified single vocabulary tokens", "LabelScheme"),
                   TraceLoggingBool(false, "Calibrated"), TraceLoggingBool(false, "SamplerApplied"),
                   TraceLoggingBool(false, "AutoregressiveDecoding"),
                   TraceLoggingBool(true, "VocabularyProjectionApplied"));
}

void engine_etw_decision_text(const char *kind, const char *text, size_t length)
{
    if (!deciding || text == NULL || !TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_INFO, 0x20))
    {
        return;
    }

    unsigned int captured = (unsigned int)(length > 262144 ? 262144 : length);
    unsigned int offset = 0;
    do
    {
        unsigned int size = captured - offset;

        if (size > 4096)
        {
            size = 4096;
        }

        TraceLoggingWriteActivity(
            engine_provider, "DecisionTextChunk",
            decision_question_active ? &decision_question_activity : &decision_activity,
            requesting ? &request_activity : NULL, TraceLoggingKeyword(0x20), TraceLoggingLevel(WINEVENT_LEVEL_INFO),
            TraceLoggingInt32(decision_question_active ? decision_question_index : -1, "QuestionIndex"),
            TraceLoggingString(kind, "Kind"), TraceLoggingUInt64((uint64_t)length, "OriginalBytes"),
            TraceLoggingUInt32(captured, "CapturedBytes"), TraceLoggingUInt32(offset, "Offset"),
            TraceLoggingBinary(text + offset, size, "Bytes"), TraceLoggingBool(length > captured, "Truncated"));
        offset += size;
    } while (offset < captured);
}

void engine_etw_decision_question_begin(int index, const char *type, int tokens, int options)
{
    decision_question_active =
        deciding && EventActivityIdControl(EVENT_ACTIVITY_CTRL_CREATE_ID, &decision_question_activity) == ERROR_SUCCESS;
    if (!decision_question_active)
    {
        return;
    }

    decision_question_index = index;
    cache_prompt_tokens = tokens;
    cache_committed_tokens = cache_reused_tokens = 0;
    cache_text_bytes = 0;
    QueryPerformanceCounter(&decision_question_started);
    DECISION_EVENT("DecisionQuestionStart", TraceLoggingOpcode(WINEVENT_OPCODE_START),
                   TraceLoggingInt32(index, "QuestionIndex"), TraceLoggingString(type, "Type"),
                   TraceLoggingInt32(tokens, "PromptTokens"), TraceLoggingInt32(options, "Options"));
}

void engine_etw_decision_prefill_end(bool success, const char *error)
{
    if (!decision_question_active)
    {
        return;
    }

    DECISION_EVENT("DecisionPrefillStop", TraceLoggingInt32(decision_question_index, "QuestionIndex"),
                   TraceLoggingBool(success, "Success"), TraceLoggingString(success ? "" : error, "Error"),
                   TraceLoggingInt32(cache_prompt_tokens, "PromptTokens"),
                   TraceLoggingInt32(cache_reused_tokens, "ReusedTokens"),
                   TraceLoggingInt32(cache_prompt_tokens - cache_reused_tokens, "ComputedTokens"),
                   TraceLoggingFloat64(elapsed_ms(decision_question_started), "ElapsedMs"));
    QueryPerformanceCounter(&decision_scoring_started);
}

void engine_etw_decision_candidate(int index, int token, double logit, double raw_probability, double probability,
                                   bool selected)
{
    if (!decision_question_active || !TraceLoggingProviderEnabled(engine_provider, WINEVENT_LEVEL_VERBOSE, 0x4))
    {
        return;
    }

    TraceLoggingWriteActivity(
        engine_provider, "DecisionCandidate", &decision_question_activity, requesting ? &request_activity : NULL,
        TraceLoggingKeyword(0x4), TraceLoggingLevel(WINEVENT_LEVEL_VERBOSE),
        TraceLoggingInt32(decision_question_index, "QuestionIndex"), TraceLoggingInt32(index, "OptionIndex"),
        TraceLoggingInt32(token, "TokenId"), TraceLoggingFloat64(logit, "Logit"),
        TraceLoggingFloat64(raw_probability, "RawProbability"), TraceLoggingFloat64(probability, "Probability"),
        TraceLoggingBool(selected, "Selected"));
}

void engine_etw_decision_question_end(bool success, const char *error, int selected, double value, double allowed_mass,
                                      double entropy)
{
    if (!decision_question_active)
    {
        return;
    }

    DECISION_EVENT("DecisionQuestionStop", TraceLoggingOpcode(WINEVENT_OPCODE_STOP),
                   TraceLoggingInt32(decision_question_index, "QuestionIndex"), TraceLoggingBool(success, "Success"),
                   TraceLoggingString(success ? "" : error, "Error"), TraceLoggingInt32(selected, "SelectedIndex"),
                   TraceLoggingBool(success, "ValueAvailable"), TraceLoggingFloat64(success ? value : 0, "Value"),
                   TraceLoggingFloat64(success ? allowed_mass : 0, "AllowedProbabilityMass"),
                   TraceLoggingFloat64(success ? entropy : 0, "EntropyNats"),
                   TraceLoggingFloat64(elapsed_ms(decision_scoring_started), "ScoringElapsedMs"),
                   TraceLoggingFloat64(elapsed_ms(decision_question_started), "ElapsedMs"));
    decision_question_active = false;
}

void engine_etw_decision_end(bool success, bool cancelled, const char *error, int completed, int input_tokens,
                             int cached_tokens)
{
    if (!deciding)
    {
        return;
    }

    decision_question_active = false;
    DECISION_EVENT("DecisionStop", TraceLoggingOpcode(WINEVENT_OPCODE_STOP), TraceLoggingBool(success, "Success"),
                   TraceLoggingBool(cancelled, "Cancelled"), TraceLoggingString(success ? "" : error, "Error"),
                   TraceLoggingInt32(completed, "QuestionsCompleted"), TraceLoggingInt32(input_tokens, "InputTokens"),
                   TraceLoggingInt32(cached_tokens, "CachedTokens"),
                   TraceLoggingFloat64(elapsed_ms(decision_started), "ElapsedMs"));
    deciding = false;
}

#ifndef INFERENCE_GENERATION_H
#define INFERENCE_GENERATION_H

#include "inference.h"
#include "sampler.h"
#include "tokenizer.h"
#include "cJSON.h"

/* Request-scoped cache inspection. raw_bytes reserves worst-case K+V output;
   decode=false captures only prefill, without changing ordinary generation. */
typedef struct
{
    bool enabled;
    bool decode;
    KvCacheSelection selection;
    size_t raw_bytes;
} KvInspection;

/* Validated per-request state. Owns formatted prompt text/IDs, enabled tools and a sampler;
   cancellation_context is borrowed and must outlive the generation call.
   max_tokens reserves output capacity, not a promised completion length. */
typedef struct
{
    bool enable_thinking;
    int max_tokens;
    /* -1 leaves reasoning bounded only by max_tokens. An explicit enabled-thinking
       budget includes both markers, reserves the closing slot, and is < max_tokens. */
    int max_reasoning_tokens;
    SamplingSettings sampling;
    Sampler *sampler;
    int *prompt_ids;
    int prompt_count;
    char *prompt_text;
    size_t prompt_length;
    cJSON *tools;
    bool inspect_logits;
    KvInspection kv;
    bool (*cancelled)(void *context);
    void *cancellation_context;
} GenerationRequest;

/* Bounded raw-model inspection, ranked by logit then lowest token ID. Each
   probability is full-vocabulary softmax BEFORE sampling policy is applied. */
typedef struct
{
    int token_id;
    float logit;
    double probability;
} LogitCandidate;

typedef struct
{
    LogitCandidate candidates[GENERATION_LOGITS_TOP_COUNT];
} TokenLogits;

/* Completed output: sampled IDs/count include terminal EOS, but decoded text
   excludes it. Text lengths are bytes, not token counts. Owns token_ids, content, reasoning,
   optional [count, vocabulary] host step_logits, and bounded inspection rows.
   raw_text owns the full decoded output including terminal EOS; inspection
   additionally owns raw_content without terminal EOS. tool_calls
   owns parsed executable calls; finish_reason borrows a static string. */
typedef struct
{
    int *token_ids;
    int count;
    /* Leading thinking block including its markers, but excluding terminal EOS. */
    int reasoning_tokens;
    bool stopped_eos;
    char *content;
    size_t content_length;
    char *reasoning;
    size_t reasoning_length;
    cJSON *tool_calls;
    const char *finish_reason;
    char *raw_content;
    size_t raw_content_length;
    char *raw_text;
    size_t raw_text_length;
    float *step_logits;
    TokenLogits *prompt_logits;
    TokenLogits *output_logits;
    /* Owned append-only [token, selected layer, selected head, dimension]
       buffers. Only kv_count initialized rows may be serialized. */
    float *kv_keys;
    float *kv_values;
    int kv_count;
} GenerationResult;

/* Parse one complete terminated JSON request, format and tokenize it, and
   validate prompt + output budget before any model/GPU allocation. Owns the
   returned prompt text/IDs and request-local sampler until generation_request_free. */
bool generation_request_parse(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                              GenerationRequest *request, char *error);
/* Same request contract plus bounded inspection settings, only for the KV
   route. Ordinary chat/logits continue to reject the inspection field. */
bool generation_request_parse_kv(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                                 GenerationRequest *request, char *error);
void generation_request_free(GenerationRequest *request);

/* Standalone generation owns a temporary GPU decoder through cleanup; model,
   tokenizer and request are borrowed. On success the caller owns result buffers. */
bool generation_run(Model *model, Tokenizer *tokenizer, const GenerationRequest *request, bool trace,
                    GenerationResult *result, char *error);
/* The caller exclusively owns this resident decoder during the call. Reuse its
   matching token prefix, then execute the same loop as the local diagnostic.
   Optional request cancellation is checked at prefill/selection boundaries.
   Leaves decoder lifetime with the caller; failed execution requires disposal. */
bool generation_run_cached(GpuDecoder *decoder, Tokenizer *tokenizer, const GenerationRequest *request, bool trace,
                           GenerationResult *result, char *error);

/* Explicit diagnostic replay, not fake inference. Stops consuming the supplied
   sampled-token stream at EOS/budget. A forced reasoning terminator consumes no
   supplied token, just as it consumes no random draw in live generation. */
bool generation_replay(Tokenizer *tokenizer, const GenerationRequest *request, const int *tokens, int count,
                       GenerationResult *result, char *error);
void generation_result_free(GenerationResult *result);

#endif

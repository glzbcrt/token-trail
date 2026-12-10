#ifndef INFERENCE_ETW_H
#define INFERENCE_ETW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "sampler.h"

#ifdef __cplusplus
extern "C"
{
#endif

    /* Best-effort process registration, independent of NVTX. Initialize before
   engine work; shut down only after every worker has stopped emitting events. */
    void engine_etw_initialize(void);
    void engine_etw_shutdown(void);
    /* Set the process-wide execution storage format before loading or starting workers. */
    void engine_etw_set_precision(bool bf16);

    /* Begin returns ownership so protocol-error callbacks cannot close an outer
   request. Durations cover handler execution, not transport delivery. */
    bool engine_etw_http_begin(const char *method, const char *path, int64_t content_length);
    void engine_etw_http_read(size_t bytes);
    void engine_etw_http_response(size_t bytes, bool complete);
    void engine_etw_http_end(int status);
    bool engine_etw_token_text_enabled(void);
    void engine_etw_token_bytes(int output_index, int token, bool selected, const unsigned char *bytes, size_t length);

    /* One thread owns a load from begin through end, including failure cleanup.
   Tensor events share its explicit ETW activity without changing ambient IDs.
   Calls outside a load are ignored; tracing never changes engine results. */
    void engine_etw_load_begin(int capacity, const char *weights_path, const char *weights_native_path);
    void engine_etw_load_end(bool success, const char *error);
    void engine_etw_tensor_read_begin(const char *name, int rank, const uint64_t *shape, size_t elements);
    void engine_etw_tensor_read_end(const char *name, bool success, const char *error);
    void engine_etw_tensor_allocated(const char *name, size_t bytes);
    void engine_etw_tensor_allocation_failed(const char *name, size_t bytes, int status);
    void engine_etw_tensor_copy_begin(const char *name, size_t bytes);
    void engine_etw_tensor_copy_end(const char *name, size_t bytes, int status);

    /* Generation events use a separate thread-owned activity. Disabled tracing
   neither inspects additional logits nor changes sampling/GPU execution. */
    void engine_etw_generation_begin(int prompt_tokens, int max_tokens, int max_reasoning_tokens, bool thinking,
                                     const SamplingSettings *sampling, uint32_t seed, bool inspect_logits,
                                     bool inspect_kv);
    void engine_etw_generation_end(bool success, bool cancelled, const char *error, int output_tokens,
                                   int reasoning_tokens, const char *finish_reason, int cache_tokens);
    bool engine_etw_generation_details_enabled(void);
    void engine_etw_phase_begin(bool prefill, int output_index, int input_token, int first, int count);
    void engine_etw_phase_end(bool success, const char *error, int cache_tokens);
    void engine_etw_token_selected(int output_index);
    void engine_etw_sampling_begin(int output_index, int position, bool forced);
    void engine_etw_sampling_end(bool success, int token, float raw_logit, double raw_probability,
                                 const SamplerDiagnostics *diagnostics, const char *error);
    void engine_etw_token_candidate(int rank, int token, float raw_logit, double raw_probability,
                                    double sampling_probability, bool selected);
    void engine_etw_prompt(const char *text, size_t length);
    void engine_etw_thinking_begin(int output_index, int max_tokens, int max_reasoning_tokens);
    void engine_etw_thinking_token(int output_index, int token, int reasoning_tokens, bool forced);
    void engine_etw_thinking_budget(int output_index, int reasoning_tokens, int max_reasoning_tokens);
    void engine_etw_thinking_end(int output_index, int token, int reasoning_tokens, const char *reason, bool completed);

    /* Text heads have their own activity, not generated tokens or a sampler.
   Output values use verbose diagnostics; raw input requires keyword 0x20. */
    void engine_etw_head_begin(bool embedding, size_t input_bytes, int input_tokens, int last_token,
                               uint64_t initialization_seed);
    void engine_etw_head_input(const char *text, size_t length);
    void engine_etw_head_prefill_begin(void);
    void engine_etw_head_prefill_end(bool success, const char *error, int cache_tokens);
    void engine_etw_head_apply_begin(void);
    void engine_etw_head_apply_end(bool success, const char *error, double source_norm, double scalar);
    void engine_etw_head_output(const double *values, int count);
    void engine_etw_head_end(bool success, const char *error);

    void engine_etw_decision_begin(int questions, size_t input_bytes);
    void engine_etw_decision_text(const char *kind, const char *text, size_t length);
    void engine_etw_decision_question_begin(int index, const char *type, int tokens, int options);
    void engine_etw_decision_prefill_end(bool success, const char *error);
    void engine_etw_decision_candidate(int index, int token, double logit, double raw_probability, double probability,
                                       bool selected);
    void engine_etw_decision_question_end(bool success, const char *error, int selected, double value,
                                          double allowed_mass, double entropy);
    void engine_etw_decision_end(bool success, bool cancelled, const char *error, int completed, int input_tokens,
                                 int cached_tokens);

    /* One logical position across all layers, observed after a successful append.
   Used ranges are causal visibility, not attention weights or memory traffic. */
    void engine_etw_cache_append(int first, const int *tokens, int count);
    void engine_etw_cache_reuse(int previous_tokens, int reused_tokens);
    bool engine_etw_cache_text_enabled(void);
    void engine_etw_cache_token_text(int position, int token, const unsigned char *bytes, size_t length);

#ifdef __cplusplus
}
#endif

#endif

#ifndef INFERENCE_INFERENCE_H
#define INFERENCE_INFERENCE_H

#include "block.h"

/* Diagnostic over supplied IDs, with selected sequence rows to project.
   output_indices borrows output_count input-row indices, not vocabulary IDs or
   RoPE positions. */
typedef struct
{
    BlockRequest sequence;
    const int *output_indices;
    int output_count;
} LogitsRequest;

/* Owned host matrices in requested output-index order. Logits rows have
   vocabulary width; optional trace rows have hidden width, one set per layer. */
typedef struct
{
    float *logits;
    float *embeddings;
    float *layer_outputs[MODEL_LAYER_COUNT];
    float *final_normalized;
} LogitsResult;

/* Exclusively used execution state: resident weights, KV history, and scratch.
   Unlike Model, this handle is mutable as tokens are appended. */
typedef struct GpuDecoder GpuDecoder;

/* Explicit ordered layer/head axes for bounded cache export. These are KV
   heads, not query heads; no device pointers escape the decoder. */
typedef struct
{
    int layers[MODEL_LAYER_COUNT];
    int layer_count;
    int heads[MODEL_KV_HEAD_COUNT];
    int head_count;
} KvCacheSelection;

/* Receives one borrowed host vocabulary row after each appended position.
   The buffer is overwritten for the next row; observers must reduce/copy now. */
typedef void (*GpuLogitsObserver)(void *context, int position, const float *logits);

#ifdef __cplusplus
extern "C"
{
#endif

    /* All model weights are resident FP32 on one GPU during execution. Per-layer
   caches belong to this invocation, not the opened metadata/file handle.
   Prefill and cached modes evaluate the same supplied IDs; neither samples.
   The caller frees returned host arrays using logits_result_free. */
    bool gpu_model_logits(Model *model, const LogitsRequest *request, LogitsResult *result, char *error);
    void logits_result_free(LogitsResult *result);

    /* Check CUDA device 0, this binary's kernels, and available memory for the
   selected resident workload before reading model assets. */
    bool gpu_decoder_check(int capacity, bool bf16, char *error);

    /* Upload all weights and allocate per-layer caches/workspaces on one GPU.
   BF16 selects two-byte weights, activations and KV; accumulation, attention
   scores/softmax and logits stay FP32. Host outputs are always expanded FP32.
   Capacity is fixed at open, at most MODEL_POSITION_LIMIT; the caller must close
   the returned decoder and serialize its use. */
    bool gpu_decoder_open(Model *model, int capacity, bool bf16, GpuDecoder **decoder, char *error);
    /* Start a request using the longest identical token prefix of resident history.
   Discard the unmatched tail logically and compute only the missing suffix.
   A complete hit projects the retained final normalized row; observers still
   receive every prompt position, reprojecting retained rows when necessary. */
    bool gpu_decoder_prefill(GpuDecoder *decoder, const int *token_ids, int count, float *last_logits,
                             GpuLogitsObserver observer, void *context, char *error);
    /* Same prefix reuse for text heads, without any vocabulary projection. */
    bool gpu_decoder_prefill_hidden(GpuDecoder *decoder, const int *token_ids, int count, float *last_hidden,
                                    char *error);
    /* Matching token count from the most recent prefix preparation; appends do not change it. */
    int gpu_decoder_reused_prefix(const GpuDecoder *decoder);
    /* Prefill or extend the sequence at contiguous positions. Borrow host IDs and
   write one vocabulary-width row into caller-owned host last_logits.
   This predicts the token AFTER the appended span; it does not sample it. */
    bool gpu_decoder_append(GpuDecoder *decoder, const int *token_ids, int count, float *last_logits, char *error);
    /* Whole-span prefill with per-position projection/observation, using the same
   single host row as last_logits. No full span-by-vocabulary matrix is kept. */
    bool gpu_decoder_append_observed(GpuDecoder *decoder, const int *token_ids, int count, float *last_logits,
                                     GpuLogitsObserver observer, void *context, char *error);
    /* Append without the vocabulary projection; copy only the last new token's
   final RMS-normalized FP32 [MODEL_HIDDEN_SIZE] row into caller-owned memory. */
    bool gpu_decoder_append_hidden(GpuDecoder *decoder, const int *token_ids, int count, float *last_hidden,
                                   char *error);
    /* Copy initialized rows only, into caller-owned FP32 [token, selected layer,
   selected KV head, dimension] arrays. K is post-normalization/RoPE; V is the
   unrotated value projection. CUDA failures poison the decoder as usual. */
    bool gpu_decoder_copy_kv(GpuDecoder *decoder, const KvCacheSelection *selection, int first, int count, float *keys,
                             float *values, char *error);
    /* Explicitly clear reusable history without re-uploading weights. Only initialized
   lengths reset: causal attention cannot read any of the discarded KV rows.
   A decoder failed by execution cannot be reset. */
    bool gpu_decoder_reset(GpuDecoder *decoder, char *error);
    /* Release every resident allocation. Accepts NULL and reports cleanup failures;
   preserve an earlier execution error separately when closing a failed decoder. */
    bool gpu_decoder_close(GpuDecoder *decoder, char *error);

#ifdef __cplusplus
}
#endif

#endif

#ifndef INFERENCE_BLOCK_H
#define INFERENCE_BLOCK_H

#include "model.h"

/* Supplied sequence for a layer-0 diagnostic, not a generation request.
   Positions control RoPE; cached selects sequential processing of the same IDs,
   while trace requests intermediate activations. ID/position arrays are borrowed
   for count entries, bounded by MODEL_POSITION_LIMIT. */
typedef struct
{
    const int *token_ids;
    const int *positions;
    int count;
    bool cached;
    bool trace;
} BlockRequest;

/* Named checkpoints through one decoder layer, also indexing trace buffers. */
typedef enum
{
    BLOCK_EMBEDDING,
    BLOCK_NORMALIZED_INPUT,
    BLOCK_QUERY,
    BLOCK_KEY,
    BLOCK_VALUE,
    BLOCK_NORMALIZED_QUERY,
    BLOCK_NORMALIZED_KEY,
    BLOCK_ROTATED_QUERY,
    BLOCK_ROTATED_KEY,
    BLOCK_CONTEXT,
    BLOCK_ATTENTION_OUTPUT,
    BLOCK_AFTER_ATTENTION,
    BLOCK_NORMALIZED_MLP,
    BLOCK_GATE,
    BLOCK_UP,
    BLOCK_GATED,
    BLOCK_MLP_OUTPUT,
    BLOCK_OUTPUT,
    BLOCK_STAGE_COUNT
} BlockStage;

/* Owned row-major host matrices: count rows by block_stage_width(stage).
   The final output is returned normally; trace also populates earlier stages. */
typedef struct
{
    float *values[BLOCK_STAGE_COUNT];
    int count;
} BlockResult;

#ifdef __cplusplus
extern "C"
{
#endif

    const char *block_stage_name(BlockStage stage);
    int block_stage_width(BlockStage stage);

    /* Executes embedding -> decoder layer 0, with invocation-owned GPU cache.
   The caller releases result host arrays with block_result_free. No owned GPU
   buffers survive return, including errors. Trace adds intermediates, not logits. */
    bool block_run(Model *model, const BlockRequest *request, BlockResult *result, char *error);
    void block_result_free(BlockResult *result);
    /* Run the layer-0 CUDA diagnostic from borrowed host embeddings and weights.
   Uploads and all device scratch/cache allocations are local to this call. */
    bool gpu_decoder_block(const float *embeddings, const BlockWeights *weights, const BlockRequest *request,
                           BlockResult *result, char *error);

#ifdef __cplusplus
}
#endif

#endif

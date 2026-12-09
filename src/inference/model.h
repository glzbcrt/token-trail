#ifndef INFERENCE_MODEL_H
#define INFERENCE_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "constants.h"

/* Validated metadata and an open safetensors file, not resident GPU weights. */
typedef struct Model Model;

/* Dimensions and serialized tensor count reported by inspect after validation. */
typedef struct {
    int vocabulary_size;
    int hidden_size;
    int tensor_count;
} ModelInfo;

/* Shared ordering for a layer's host tensors and corresponding GPU pointers. */
typedef enum {
    BLOCK_INPUT_NORM,
    BLOCK_POST_NORM,
    BLOCK_QUERY_WEIGHT,
    BLOCK_KEY_WEIGHT,
    BLOCK_VALUE_WEIGHT,
    BLOCK_ATTENTION_WEIGHT,
    BLOCK_QUERY_NORM,
    BLOCK_KEY_NORM,
    BLOCK_GATE_WEIGHT,
    BLOCK_UP_WEIGHT,
    BLOCK_DOWN_WEIGHT,
    BLOCK_WEIGHT_COUNT
} BlockWeight;

/* Owned FP32 host tensors for one decoder layer, indexed by BlockWeight.
   Each elements entry is a scalar count, not a byte count. Names and shapes are
   borrowed from Model until model_close; shape[1]=0 denotes a rank-one tensor. */
typedef struct {
    float *values[BLOCK_WEIGHT_COUNT];
    size_t elements[BLOCK_WEIGHT_COUNT];
    const char *names[BLOCK_WEIGHT_COUNT];
    const uint64_t *shapes[BLOCK_WEIGHT_COUNT];
} BlockWeights;

#ifdef __cplusplus
extern "C" {
#endif

/* Validate the pinned config and safetensors layout without loading all weights
   or initializing CUDA. The caller owns the handle, even if later GPU work fails. */
bool model_open(const char *directory, Model **model, char *error);
/* Borrow metadata for the lifetime of the opened model; do not free it. */
const ModelInfo *model_info(const Model *model);
/* Borrow the absolute UTF-8 weights filename; NULL if path resolution failed. */
const char *model_weights_path(const Model *model);
/* Borrow the opened file's native device path, or NULL if unavailable. */
const char *model_weights_native_path(const Model *model);
/* Expand the BF16 input embedding to an owned [vocabulary, hidden] FP32 host
   table. This same table supplies the tied output projection. */
bool model_load_embedding_weights(Model *model, float **weights, char *error);
/* Decoder layer 0 only. The caller releases all returned FP32 tensors with
   model_free_block_weights; partial loads are cleaned up before failure. */
bool model_load_block_weights(Model *model, BlockWeights *weights, char *error);
/* Expand one selected layer; release the owned arrays with model_free_block_weights.
   Loading one layer at a time bounds temporary host memory during GPU upload. */
bool model_load_layer_weights(Model *model, int layer, BlockWeights *weights, char *error);
/* Return the owned hidden-width FP32 vector applied after the last decoder layer. */
bool model_load_final_norm(Model *model, float **weights, char *error);
void model_free_block_weights(BlockWeights *weights);
/* Close the file and release metadata; previously returned host arrays are separate. */
void model_close(Model *model);

#ifdef __cplusplus
}
#endif

#endif

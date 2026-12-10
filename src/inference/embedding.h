#ifndef INFERENCE_EMBEDDING_H
#define INFERENCE_EMBEDDING_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Upload a borrowed host embedding table and gather rows in token-ID order.
   Returned [token_count, hidden_size] rows are owned host memory; device
   allocations do not survive the call. Repeated IDs produce repeated rows. */
    bool gpu_embeddings(const float *weights, int vocabulary_size, int hidden_size, const int *token_ids,
                        int token_count, float **rows, char *error);
    /* Internal GPU composition seam: gather directly from resident device weights
   into device rows. All pointers are borrowed device allocations, hidden width
   is MODEL_HIDDEN_SIZE, and the caller has validated IDs against its table. */
    bool gpu_embeddings_device(const float *weights, const int *token_ids, int token_count, float *rows, char *error);
    bool gpu_embeddings_device_bf16(const void *weights, const int *token_ids, int token_count, void *rows,
                                    char *error);

#ifdef __cplusplus
}
#endif

#endif

#ifndef INFERENCE_TEXT_HEADS_H
#define INFERENCE_TEXT_HEADS_H

#include "inference.h"
#include "tokenizer.h"

#define TEXT_HEAD_DEMO_SEED UINT64_C(42)

typedef enum
{
    TEXT_HEAD_EMBEDDING,
    TEXT_HEAD_SCORE
} TextHead;

typedef struct
{
    int *token_ids;
    int count;
    char *text;
    size_t length;
} TextHeadRequest;

typedef struct
{
    double embedding[MODEL_HIDDEN_SIZE];
    double score;
    double source_l2_norm;
} TextHeadResult;

/* Own token IDs and decoded text for one nonempty raw-text input, without chat wrapping or
   automatic BOS/EOS. Accept input and optional pinned model; reject other fields.
   Failed parsing releases partial ownership. Context limits do not truncate. */
bool text_head_request_parse(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                             TextHeadRequest *request, char *error);
void text_head_request_free(TextHeadRequest *request);

/* Reset the exclusively held resident decoder and prefill once. Both heads
   use the last input token's final RMSNorm row, never logits or sampled tokens.
   The scalar head is a fixed-seed, untrained FP32 linear projection with zero bias. */
bool text_head_run(GpuDecoder *decoder, const Tokenizer *tokenizer, const TextHeadRequest *request, TextHead head,
                   TextHeadResult *result, char *error);

#endif

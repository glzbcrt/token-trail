#ifndef INFERENCE_TOKENIZER_H
#define INFERENCE_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>

#include "constants.h"

/* Immutable lookup state for the pinned byte-level BPE pipeline. */
typedef struct Tokenizer Tokenizer;

/* The opened tokenizer owns its parsed asset, vocabulary bytes, merges and regex.
   No configuration, weights, GPU resources or Python runtime are loaded. */
bool tokenizer_open(const char *directory, Tokenizer **tokenizer, char *error);
void tokenizer_close(Tokenizer *tokenizer);

/* Match added tokens, then NFC-normalize/pretokenize/BPE-merge ordinary spans.
   Input is length-delimited UTF-8, including embedded NUL. The caller frees
   the returned ID array; normalization means byte-identical round trips are
   not guaranteed. No automatic BOS token is added. */
bool tokenizer_encode(const Tokenizer *tokenizer, const char *text, size_t length,
                      int **ids, int *count, char *error);
/* Concatenate token bytes before lossy UTF-8 decoding, optionally omitting
   asset-marked special tokens. The caller frees text and uses length because
   decoded text may contain embedded NUL. This is not autoregressive inference. */
bool tokenizer_decode(const Tokenizer *tokenizer, const int *ids, int count,
                      bool skip_special, char **text, size_t *length, char *error);
/* Borrow exact token bytes until tokenizer_close. False with NULL/zero outputs
   means this ID has no tokenizer entry, including reserved model-only slots. */
bool tokenizer_token_bytes(const Tokenizer *tokenizer, int id,
                           const unsigned char **bytes, size_t *length);

#endif

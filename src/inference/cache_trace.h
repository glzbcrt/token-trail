#ifndef INFERENCE_CACHE_TRACE_H
#define INFERENCE_CACHE_TRACE_H

#include "etw.h"
#include "tokenizer.h"

static inline void cache_trace_text(const Tokenizer *tokenizer, int first, const int *tokens, int count)
{
    if (!engine_etw_cache_text_enabled())
    {
        return;
    }

    for (int index = 0; index < count; ++index)
    {
        const unsigned char *bytes;
        size_t length;

        if (tokenizer_token_bytes(tokenizer, tokens[index], &bytes, &length))
        {
            engine_etw_cache_token_text(first + index, tokens[index], bytes, length);
        }
    }
}

#endif

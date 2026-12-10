#include "text_heads.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json_input.h"
#include "profiling.h"
#include "etw.h"
#include "cache_trace.h"

void text_head_request_free(TextHeadRequest *request)
{
    free(request->token_ids);
    free(request->text);
    memset(request, 0, sizeof(*request));
}

bool text_head_request_parse(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                             TextHeadRequest *request, char *error)
{
    memset(request, 0, sizeof(*request));
    cJSON *object = length <= TOKENIZER_TEXT_LIMIT && json_utf8_valid(json, length)
                        ? cJSON_ParseWithLengthOpts(json, length + 1, NULL, true)
                        : NULL;
    bool success = false;
    const char *input = NULL, *cursor = json;
    size_t input_length = 0;
    unsigned int seen = 0;
    snprintf(error, MODEL_ERROR_CAPACITY,
             "Invalid text-head request: require one nonempty input string "
             "and optional model \"%s\"; arrays and generation settings are not supported.",
             MODEL_ID);
    if (context_size < 1 || context_size > MODEL_POSITION_LIMIT || !cJSON_IsObject(object) || !json_numbers_valid(json))
    {
        goto cleanup;
    }

    const cJSON *field;
    cJSON_ArrayForEach(field, object)
    {
        if (json_next_string_length(&cursor) != strlen(field->string))
        {
            goto cleanup;
        }

        int index = strcmp(field->string, "input") == 0 ? 0 : strcmp(field->string, "model") == 0 ? 1 : 2;

        if (index == 2 || (seen & (1u << index)) != 0 || !cJSON_IsString(field))
        {
            goto cleanup;
        }

        seen |= 1u << index;
        size_t bytes = json_next_string_length(&cursor);

        if (index == 0)
        {
            input = field->valuestring;
            input_length = bytes;
        }
        else if (bytes != strlen(MODEL_ID) || memcmp(field->valuestring, MODEL_ID, bytes) != 0)
        {
            goto cleanup;
        }
    }

    if (input == NULL || input_length == 0 || input_length > TOKENIZER_TEXT_LIMIT)
    {
        goto cleanup;
    }

    if (!tokenizer_encode(tokenizer, input, input_length, &request->token_ids, &request->count, error))
    {
        goto cleanup;
    }

    if (request->count < 1 || request->count > context_size)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "Text-head context overflow: %d input tokens must fit in "
                 "1..%d; no truncation.",
                 request->count, context_size);
        goto cleanup;
    }

    request->text = malloc(input_length + 1);

    if (request->text == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate text-head input.");
        goto cleanup;
    }

    memcpy(request->text, input, input_length);
    request->text[input_length] = '\0';
    request->length = input_length;
    success = true;

cleanup:
    cJSON_Delete(object);

    if (!success)
    {
        text_head_request_free(request);
    }

    return success;
}

static float demo_weight(uint64_t *state)
{
    *state += SPLITMIX64_INCREMENT;
    uint64_t mixed = *state;
    mixed = (mixed ^ (mixed >> SPLITMIX64_SHIFT_1)) * SPLITMIX64_MULTIPLIER_1;
    mixed = (mixed ^ (mixed >> SPLITMIX64_SHIFT_2)) * SPLITMIX64_MULTIPLIER_2;
    mixed ^= mixed >> SPLITMIX64_SHIFT_3;
    double uniform = (double)(mixed >> SAMPLER_RANDOM_DISCARD_BITS) / SAMPLER_RANDOM_SCALE;

    return (float)((2.0 * uniform - 1.0) / sqrt((double)MODEL_HIDDEN_SIZE));
}

bool text_head_run(GpuDecoder *decoder, const Tokenizer *tokenizer, const TextHeadRequest *request, TextHead head,
                   TextHeadResult *result, char *error)
{
    float hidden[MODEL_HIDDEN_SIZE];
    memset(result, 0, sizeof(*result));
    profiling_begin(head == TEXT_HEAD_EMBEDDING ? "head.embedding" : "head.score.untrained");
    char label[256];
    snprintf(label, sizeof(label),
             "head[input_tokens=%d,input_bytes=%zu,hidden=%d,output=%d,"
             "sampler=none,vocabulary_projection=skipped]",
             request->count, request->length, MODEL_HIDDEN_SIZE, head == TEXT_HEAD_EMBEDDING ? MODEL_HIDDEN_SIZE : 1);
    profiling_mark(label);

    if (head == TEXT_HEAD_SCORE)
    {
        snprintf(label, sizeof(label),
                 "head.linear_demo[weight_initialization=splitmix64_uniform_f32,"
                 "initialization_seed=%llu,bias=0,trained=false]",
                 (unsigned long long)TEXT_HEAD_DEMO_SEED);
        profiling_mark(label);
    }
    else
    {
        profiling_mark("head.last_token_l2[pooling=last_token,source=final_rms_norm,trained=false]");
    }

    engine_etw_head_begin(head == TEXT_HEAD_EMBEDDING, request->length, request->count,
                          request->token_ids[request->count - 1], TEXT_HEAD_DEMO_SEED);
    engine_etw_head_input(request->text, request->length);
    engine_etw_head_prefill_begin();
    profiling_begin("prefill");
    bool success = gpu_decoder_prefill_hidden(decoder, request->token_ids, request->count, hidden, error);

    if (success)
    {
        cache_trace_text(tokenizer, 0, request->token_ids, request->count);
    }

    profiling_end();
    engine_etw_head_prefill_end(success, error, success ? request->count : 0);

    if (success)
    {
        profiling_begin(head == TEXT_HEAD_EMBEDDING ? "head.apply.l2_normalization" : "head.apply.linear_projection");
        engine_etw_head_apply_begin();
        double squared = 0;

        for (int index = 0; index < MODEL_HIDDEN_SIZE; ++index)
        {
            squared += (double)hidden[index] * hidden[index];
        }

        result->source_l2_norm = sqrt(squared);

        if (!isfinite(result->source_l2_norm) || (head == TEXT_HEAD_EMBEDDING && result->source_l2_norm <= 0))
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Final hidden state has no usable finite L2 norm.");
            success = false;
        }
        else
        {
            uint64_t state = TEXT_HEAD_DEMO_SEED;

            for (int index = 0; index < MODEL_HIDDEN_SIZE; ++index)
            {
                if (head == TEXT_HEAD_EMBEDDING)
                {
                    result->embedding[index] = hidden[index] / result->source_l2_norm;
                }
                else
                {
                    result->score += (double)demo_weight(&state) * hidden[index];
                }
            }
        }

        if (success && !isfinite(result->score))
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Scalar head returned a non-finite value.");
            success = false;
        }

        engine_etw_head_apply_end(success, error, result->source_l2_norm, result->score);

        if (success)
        {
            if (head == TEXT_HEAD_EMBEDDING)
            {
                snprintf(label, sizeof(label), "head.result[source_l2_norm=%.17g,output_dimensions=%d]",
                         result->source_l2_norm, MODEL_HIDDEN_SIZE);
            }
            else
            {
                snprintf(label, sizeof(label), "head.result[source_l2_norm=%.17g,scalar=%.17g]", result->source_l2_norm,
                         result->score);
            }

            profiling_mark(label);
        }

        profiling_end();
    }

    if (success)
    {
        engine_etw_head_output(head == TEXT_HEAD_EMBEDDING ? result->embedding : &result->score,
                               head == TEXT_HEAD_EMBEDDING ? MODEL_HIDDEN_SIZE : 1);
    }

    engine_etw_head_end(success, error);
    profiling_mark(success ? "head.completed" : "head.failed");
    profiling_end();

    return success;
}

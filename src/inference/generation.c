#include "generation.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "etw.h"
#include "json_input.h"
#include "profiling.h"
#include "cache_trace.h"

static bool nul_escape(const char *first, const char *last)
{
    for (const char *cursor = first; last - cursor >= 6; ++cursor)
    {
        if (*cursor == '\\')
        {
            if (memcmp(cursor, "\\u0000", 6) == 0)
            {
                return true;
            }

            ++cursor;
        }
    }

    return false;
}

/* Extract an owned copy of the original messages JSON instead of reprinting
   cJSON strings, which would lose content following an escaped NUL. */
static char *messages_source(const char *json, size_t length, const cJSON *object)
{
    const char *cursor = json;
    char *messages = NULL;
    const cJSON *field;
    /* Keep messages in their original serialized form. Printing a cJSON subtree
       would truncate escaped NUL in content; chat_format needs original lengths.
       cJSON itself finds every value's end, including nested arrays/objects. */
    cJSON_ArrayForEach(field, object)
    {
        while (*cursor != '"')
        {
            ++cursor;
        }

        const char *key = cursor++;

        while (*cursor != '"')
        {
            if (*cursor++ == '\\')
            {
                ++cursor;
            }
        }

        if (nul_escape(key, ++cursor))
        {
            goto invalid;
        }
        while (*cursor != ':')
        {
            ++cursor;
        }

        ++cursor;
        const char *end = NULL;
        cJSON *value = cJSON_ParseWithLengthOpts(cursor, length - (size_t)(cursor - json), &end, false);

        if (value == NULL)
        {
            goto invalid;
        }

        cJSON_Delete(value);

        if (strcmp(field->string, "messages") == 0)
        {
            size_t bytes = (size_t)(end - cursor);
            messages = malloc(bytes + 1);

            if (messages == NULL)
            {
                goto invalid;
            }

            memcpy(messages, cursor, bytes);
            messages[bytes] = '\0';
        }
        else if (nul_escape(cursor, end))
        {
            goto invalid;
        }

        cursor = end;
    }

    return messages;

invalid:
    free(messages);

    return NULL;
}

void generation_request_free(GenerationRequest *request)
{
    sampler_close(request->sampler);
    free(request->prompt_ids);
    free(request->prompt_text);
    cJSON_Delete(request->tools);
    memset(request, 0, sizeof(*request));
}

static bool kv_indices(const cJSON *array, int limit, int *ids, int *count)
{
    bool seen[MODEL_LAYER_COUNT] = {false};
    int length = cJSON_GetArraySize(array);

    if (!cJSON_IsArray(array) || length < 1 || length > limit)
    {
        return false;
    }

    *count = 0;
    const cJSON *item;
    cJSON_ArrayForEach(item, array)
    {
        if (!json_integer_range(item, 0, limit - 1) || seen[(int)item->valuedouble])
        {
            return false;
        }

        int id = (int)item->valuedouble;
        seen[id] = true;
        ids[(*count)++] = id;
    }

    return true;
}

static bool kv_options(const cJSON *object, GenerationRequest *request, char *error)
{
    KvInspection *kv = &request->kv;
    const int defaults[] = {0, MODEL_LAYER_COUNT / 2, MODEL_LAYER_COUNT - 1};
    memcpy(kv->selection.layers, defaults, sizeof(defaults));
    kv->selection.layer_count = (int)(sizeof(defaults) / sizeof(defaults[0]));
    kv->selection.heads[0] = 0;
    kv->selection.head_count = 1;
    kv->enabled = true;
    kv->decode = true;
    snprintf(error, MODEL_ERROR_CAPACITY,
             "Invalid inspection: require unique nonempty layers in [0,%d), "
             "kv_heads in [0,%d), and capture prefill|prefill_and_decode.",
             MODEL_LAYER_COUNT, MODEL_KV_HEAD_COUNT);
    if (object != NULL)
    {
        if (!cJSON_IsObject(object))
        {
            return false;
        }

        unsigned int seen = 0;
        const cJSON *field;
        cJSON_ArrayForEach(field, object)
        {
            int index = strcmp(field->string, "layers") == 0     ? 0
                        : strcmp(field->string, "kv_heads") == 0 ? 1
                        : strcmp(field->string, "capture") == 0  ? 2
                                                                 : 3;
            if (index == 3 || (seen & (1u << index)) != 0)
            {
                return false;
            }

            seen |= 1u << index;

            if (index == 0 && !kv_indices(field, MODEL_LAYER_COUNT, kv->selection.layers, &kv->selection.layer_count))
            {
                return false;
            }

            if (index == 1 && !kv_indices(field, MODEL_KV_HEAD_COUNT, kv->selection.heads, &kv->selection.head_count))
            {
                return false;
            }

            if (index == 2)
            {
                if (!cJSON_IsString(field) || (strcmp(field->valuestring, "prefill") != 0 &&
                                               strcmp(field->valuestring, "prefill_and_decode") != 0))
                {
                    return false;
                }

                kv->decode = strcmp(field->valuestring, "prefill_and_decode") == 0;
            }
        }
    }

    size_t rows = (size_t)request->prompt_count + (kv->decode ? request->max_tokens - 1 : 0);
    kv->raw_bytes =
        rows * kv->selection.layer_count * kv->selection.head_count * MODEL_HEAD_DIMENSION * 2 * sizeof(float);
    if (kv->raw_bytes > KV_INSPECTION_RAW_BYTE_LIMIT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "KV capture requires %zu raw bytes; limit is %d. "
                 "Select fewer layers/heads or a smaller output budget.",
                 kv->raw_bytes, KV_INSPECTION_RAW_BYTE_LIMIT);
        return false;
    }

    return true;
}

static bool parse_request(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                          GenerationRequest *request, bool kv, char *error)
{
    memset(request, 0, sizeof(*request));
    cJSON *object = length <= TOKENIZER_TEXT_LIMIT && json_utf8_valid(json, length)
                        ? cJSON_ParseWithLengthOpts(json, length + 1, NULL, true)
                        : NULL;
    char *messages = NULL;
    ChatPrompt prompt = {0};
    bool success = false;
    snprintf(error, MODEL_ERROR_CAPACITY,
             "Invalid generation request: require messages and supported "
             "model/thinking/budget/sampling/tools settings with correct types and ranges.");
    if (context_size < 1 || context_size > MODEL_POSITION_LIMIT || !cJSON_IsObject(object) || !json_numbers_valid(json))
    {
        goto cleanup;
    }

    const char *names[] = {
        "messages", "model",  "enable_thinking",      "max_tokens", "temperature", "top_k",     "top_p",
        "seed",     "stream", "max_reasoning_tokens", "tools",      "tool_choice", "inspection"};
    int field_count = kv ? 13 : 12;
    unsigned int seen = 0;
    const cJSON *field;
    cJSON_ArrayForEach(field, object)
    {
        int index = 0;

        while (index < field_count && strcmp(field->string, names[index]) != 0)
        {
            ++index;
        }

        if (index == field_count || (seen & (1u << index)) != 0)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Unknown or duplicate request field: %s.", field->string);
            goto cleanup;
        }

        seen |= 1u << index;
    }

    messages = messages_source(json, length, object);

    if (messages == NULL)
    {
        goto cleanup;
    }

    const cJSON *model = cJSON_GetObjectItemCaseSensitive(object, "model");
    const cJSON *thinking = cJSON_GetObjectItemCaseSensitive(object, "enable_thinking");
    const cJSON *budget = cJSON_GetObjectItemCaseSensitive(object, "max_tokens");
    const cJSON *reasoning_budget = cJSON_GetObjectItemCaseSensitive(object, "max_reasoning_tokens");
    const cJSON *stream = cJSON_GetObjectItemCaseSensitive(object, "stream");
    uint32_t seed;
    bool has_seed;

    if ((model != NULL && (!cJSON_IsString(model) || strcmp(model->valuestring, MODEL_ID) != 0)) ||
        (thinking != NULL && !cJSON_IsBool(thinking)) ||
        (budget != NULL && !json_integer_range(budget, 1, context_size)) || (stream != NULL && !cJSON_IsFalse(stream)))
    {
        goto cleanup;
    }

    request->enable_thinking = cJSON_IsTrue(thinking);
    request->max_tokens = budget == NULL ? GENERATION_DEFAULT_MAX_TOKENS : (int)budget->valuedouble;
    request->max_reasoning_tokens = -1;

    if (request->enable_thinking && reasoning_budget != NULL)
    {
        if (!json_integer_range(reasoning_budget, 2, context_size) ||
            reasoning_budget->valuedouble >= request->max_tokens)
        {
            snprintf(error, MODEL_ERROR_CAPACITY,
                     "When enable_thinking is true, max_reasoning_tokens must be an integer >= 2 "
                     "and max_tokens must be greater than max_reasoning_tokens. "
                     "Both <think> and </think> count toward both budgets.");
            goto cleanup;
        }

        request->max_reasoning_tokens = (int)reasoning_budget->valuedouble;
    }

    request->sampling = sampling_defaults(request->enable_thinking);

    if (!json_sampling_options(object, &request->sampling, &seed, &has_seed))
    {
        goto cleanup;
    }

    if (!chat_format(messages, strlen(messages), request->enable_thinking,
                     cJSON_GetObjectItemCaseSensitive(object, "tools"),
                     cJSON_GetObjectItemCaseSensitive(object, "tool_choice"), &prompt, error) ||
        !tokenizer_encode(tokenizer, prompt.text, prompt.length, &request->prompt_ids, &request->prompt_count, error))
    {
        goto cleanup;
    }

    if (request->prompt_count + request->max_tokens > context_size)
    {
        snprintf(error, MODEL_ERROR_CAPACITY,
                 "Generation context overflow: %d prompt + %d requested "
                 "output tokens exceeds %d; no truncation or budget reduction.",
                 request->prompt_count, request->max_tokens, context_size);
        goto cleanup;
    }

    if (kv && !kv_options(cJSON_GetObjectItemCaseSensitive(object, "inspection"), request, error))
    {
        goto cleanup;
    }

    if (!sampler_open(&request->sampling, has_seed ? &seed : NULL, &request->sampler, error))
    {
        goto cleanup;
    }

    request->prompt_text = prompt.text;
    request->prompt_length = prompt.length;
    request->tools = prompt.tools;
    memset(&prompt, 0, sizeof(prompt));
    success = true;

cleanup:
    free(messages);
    chat_prompt_free(&prompt);
    cJSON_Delete(object);

    if (!success)
    {
        generation_request_free(request);
    }

    return success;
}

bool generation_request_parse(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                              GenerationRequest *request, char *error)
{
    return parse_request(tokenizer, context_size, json, length, request, false, error);
}

bool generation_request_parse_kv(Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                                 GenerationRequest *request, char *error)
{
    return parse_request(tokenizer, context_size, json, length, request, true, error);
}

void generation_result_free(GenerationResult *result)
{
    free(result->token_ids);
    free(result->content);
    free(result->reasoning);
    free(result->raw_content);
    free(result->raw_text);
    cJSON_Delete(result->tool_calls);
    free(result->step_logits);
    free(result->prompt_logits);
    free(result->output_logits);
    free(result->kv_keys);
    free(result->kv_values);
    memset(result, 0, sizeof(*result));
}

typedef struct
{
    bool active;
    int tokens;
} ReasoningBudget;

static bool reasoning_end_due(const GenerationRequest *request, const ReasoningBudget *budget)
{
    /* The opening marker is counted already; reserve the final slot for the closing marker. */
    return request->enable_thinking && request->max_reasoning_tokens >= 0 && budget->active &&
           budget->tokens >= request->max_reasoning_tokens - 1;
}

/* Count every selected ID, including EOS. EOS takes precedence over budget
   exhaustion when both stop conditions are reached by the same selection. */
static bool record_token(const GenerationRequest *request, GenerationResult *result, ReasoningBudget *budget, int token)
{
    result->stopped_eos = token == MODEL_IM_END_TOKEN_ID || token == MODEL_END_OF_TEXT_TOKEN_ID;

    if (result->count == 0)
    {
        budget->active = request->enable_thinking && token == MODEL_THINK_TOKEN_ID;
        budget->tokens = budget->active ? 1 : 0;
    }
    else if (budget->active)
    {
        if (!result->stopped_eos)
        {
            ++budget->tokens;
        }

        if (token == MODEL_THINK_END_TOKEN_ID)
        {
            budget->active = false;
        }
        else if (result->stopped_eos)
        {
            budget->active = false;
        }
    }

    result->reasoning_tokens = budget->tokens;
    result->token_ids[result->count++] = token;

    return result->stopped_eos || result->count == request->max_tokens;
}

static void thinking_stop(const GenerationResult *result, bool *open, const char *reason, bool completed)
{
    engine_etw_thinking_end(result->count - 1, result->token_ids[result->count - 1], result->reasoning_tokens, reason,
                            completed);
    char label[192];
    snprintf(label, sizeof(label), "thinking.stop[reason=%s,reasoning_tokens=%d,completed=%s]", reason,
             result->reasoning_tokens, completed ? "true" : "false");
    profiling_mark(label);
    *open = false;
}

static void thinking_observe(const GenerationRequest *request, const GenerationResult *result,
                             const ReasoningBudget *budget, int token, bool forced, bool stopped, bool *open)
{
    int index = result->count - 1;
    char label[192];

    if (index == 0 && request->enable_thinking && token == MODEL_THINK_TOKEN_ID)
    {
        *open = true;
        engine_etw_thinking_begin(index, request->max_tokens, request->max_reasoning_tokens);
    }

    if (!*open)
    {
        return;
    }

    if (forced)
    {
        engine_etw_thinking_budget(index, budget->tokens - 1, request->max_reasoning_tokens);
        snprintf(label, sizeof(label), "thinking.budget_reached[reasoning_tokens=%d,max_reasoning_tokens=%d]",
                 budget->tokens - 1, request->max_reasoning_tokens);
        profiling_mark(label);
    }

    if (!result->stopped_eos)
    {
        engine_etw_thinking_token(index, token, budget->tokens, forced);
        snprintf(label, sizeof(label), "thinking.token[output_index=%d,token_id=%d,reasoning_tokens=%d,forced=%s]",
                 index, token, budget->tokens, forced ? "true" : "false");
        profiling_mark(label);
    }

    if (!budget->active || stopped)
    {
        const char *reason = token == MODEL_THINK_END_TOKEN_ID ? (forced ? "reasoning_budget" : "end_marker")
                             : result->stopped_eos             ? "eos"
                                                               : "max_tokens";
        thinking_stop(result, open, reason, token == MODEL_THINK_END_TOKEN_ID);
    }
}

/* Preserve the complete selected sequence before processing assistant content.
   Existing answer/inspection text excludes EOS; raw_text includes every selected token. */
static bool finish_result(Tokenizer *tokenizer, const GenerationRequest *request, GenerationResult *result, char *error)
{
    if (!tokenizer_decode(tokenizer, result->token_ids, result->count, false, &result->raw_text,
                          &result->raw_text_length, error))
    {
        return false;
    }

    /* Decode the EOS-free byte sequence as a whole, not once per token.
       The sampled terminal EOS counts in usage but never contributes text. */
    int text_count = result->count - (result->stopped_eos ? 1 : 0);

    if (!tokenizer_decode(tokenizer, result->token_ids, text_count, false, &result->content, &result->content_length,
                          error))
    {
        return false;
    }

    if (request->inspect_logits || request->kv.enabled)
    {
        result->raw_content = malloc(result->content_length + 1);

        if (result->raw_content == NULL)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate raw inspection output.");

            return false;
        }

        memcpy(result->raw_content, result->content, result->content_length + 1);
        result->raw_content_length = result->content_length;
    }

    if (request->enable_thinking && result->content_length >= 7 && memcmp(result->content, "<think>", 7) == 0)
    {
        size_t closing = result->content_length;

        for (size_t offset = 7; offset + 8 <= result->content_length; ++offset)
        {
            if (memcmp(result->content + offset, "</think>", 8) == 0)
            {
                closing = offset;
                break;
            }
        }

        result->reasoning_length = closing - 7;
        result->reasoning = malloc(result->reasoning_length + 1);

        if (result->reasoning == NULL)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate reasoning output.");

            return false;
        }

        memcpy(result->reasoning, result->content + 7, result->reasoning_length);
        result->reasoning[result->reasoning_length] = '\0';
        /* No whitespace cleanup: remove only the leading block's markers.
           An unclosed block is unfinished reasoning, even if an EOS stopped it. */
        size_t answer = closing == result->content_length ? closing : closing + 8;
        result->content_length -= answer;
        memmove(result->content, result->content + answer, result->content_length);
        result->content[result->content_length] = '\0';
    }

    if (result->stopped_eos &&
        !chat_parse_tool_calls(request->tools, result->content, &result->content_length, &result->tool_calls, error))
    {
        return false;
    }

    result->finish_reason = result->tool_calls != NULL ? "tool_calls" : result->stopped_eos ? "stop" : "length";

    return true;
}

bool generation_replay(Tokenizer *tokenizer, const GenerationRequest *request, const int *tokens, int count,
                       GenerationResult *result, char *error)
{
    memset(result, 0, sizeof(*result));
    result->token_ids = malloc((size_t)request->max_tokens * sizeof(int));

    if (result->token_ids == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate generated token IDs.");

        return false;
    }

    ReasoningBudget budget = {0};
    int index = 0;

    while (index < count || reasoning_end_due(request, &budget))
    {
        int token = reasoning_end_due(request, &budget) ? MODEL_THINK_END_TOKEN_ID : tokens[index++];

        if (record_token(request, result, &budget, token))
        {
            bool success = finish_result(tokenizer, request, result, error);

            if (!success)
            {
                generation_result_free(result);
            }

            return success;
        }
    }

    snprintf(error, MODEL_ERROR_CAPACITY, "Replay stream ended before EOS or the requested output budget.");
    generation_result_free(result);

    return false;
}

static bool generation_cancelled(const GenerationRequest *request, char *error)
{
    if (request->cancelled != NULL && request->cancelled(request->cancellation_context))
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Generation cancelled at a token boundary.");

        return true;
    }

    return false;
}

/* Discard each full row after reducing it. Ascending ID traversal and strict
   comparisons preserve lowest-ID ties without sorting/retaining the vocabulary. */
static void inspect_logits(TokenLogits *output, const float *logits)
{
    LogitCandidate *top = output->candidates;

    for (int index = 0; index < GENERATION_LOGITS_TOP_COUNT; ++index)
    {
        top[index].token_id = -1;
        top[index].logit = -INFINITY;
        top[index].probability = 0;
    }

    for (int id = 0; id < MODEL_VOCABULARY_SIZE; ++id)
    {
        if (logits[id] <= top[GENERATION_LOGITS_TOP_COUNT - 1].logit)
        {
            continue;
        }

        int index = GENERATION_LOGITS_TOP_COUNT - 1;

        while (index > 0 && logits[id] > top[index - 1].logit)
        {
            top[index] = top[index - 1];
            --index;
        }

        top[index].token_id = id;
        top[index].logit = logits[id];
    }

    double denominator = 0;
    double maximum = top[0].logit;

    for (int id = 0; id < MODEL_VOCABULARY_SIZE; ++id)
    {
        denominator += exp((double)logits[id] - maximum);
    }

    for (int index = 0; index < GENERATION_LOGITS_TOP_COUNT; ++index)
    {
        top[index].probability = exp((double)top[index].logit - maximum) / denominator;
    }
}

static void inspect_prompt(void *context, int position, const float *logits)
{
    TokenLogits *rows = context;
    inspect_logits(&rows[position], logits);
}

static bool capture_kv(GpuDecoder *decoder, const GenerationRequest *request, GenerationResult *result, int first,
                       int count, char *error)
{
    if (!request->kv.enabled || (first != 0 && !request->kv.decode))
    {
        return true;
    }

    const KvCacheSelection *selection = &request->kv.selection;
    size_t offset = (size_t)first * selection->layer_count * selection->head_count * MODEL_HEAD_DIMENSION;

    if (!gpu_decoder_copy_kv(decoder, selection, first, count, result->kv_keys + offset, result->kv_values + offset,
                             error))
    {
        return false;
    }

    result->kv_count += count;

    return true;
}

/* Shared real-generation loop: reuse a matching prefix, prefill, sample, and append only when
   another prediction is needed. Decoder lifetime and outer profiling belong
   to the wrapper; this function owns temporary logits and failed-result cleanup. */
static bool generation_run_with_decoder(GpuDecoder *decoder, Tokenizer *tokenizer, const GenerationRequest *request,
                                        bool trace, GenerationResult *result, char *error)
{
    const int vocabulary = MODEL_VOCABULARY_SIZE;
    float *logits = NULL;
    bool success = false;
    bool cancelled = false;
    bool token_range_open = false;
    bool thinking_open = false;
    bool thinking_tokens = request->enable_thinking;
    bool token_group_open = true;
    int cache_tokens = 0;
    ReasoningBudget budget = {0};

    profiling_begin(request->enable_thinking ? "thinking-tokens" : "non-thinking-tokens");
    memset(result, 0, sizeof(*result));
    engine_etw_generation_begin(request->prompt_count, request->max_tokens, request->max_reasoning_tokens,
                                request->enable_thinking, &request->sampling, sampler_seed(request->sampler),
                                request->inspect_logits, request->kv.enabled);
    engine_etw_prompt(request->prompt_text, request->prompt_length);
    logits = malloc((size_t)vocabulary * sizeof(float));
    result->token_ids = malloc((size_t)request->max_tokens * sizeof(int));

    if (trace)
    {
        result->step_logits = malloc((size_t)request->max_tokens * vocabulary * sizeof(float));
    }

    if (request->inspect_logits)
    {
        result->prompt_logits = malloc((size_t)request->prompt_count * sizeof(TokenLogits));
        result->output_logits = malloc((size_t)request->max_tokens * sizeof(TokenLogits));
    }

    if (request->kv.enabled)
    {
        result->kv_keys = malloc(request->kv.raw_bytes / 2);
        result->kv_values = malloc(request->kv.raw_bytes / 2);
    }

    if (logits == NULL || result->token_ids == NULL || (trace && result->step_logits == NULL) ||
        (request->inspect_logits && (result->prompt_logits == NULL || result->output_logits == NULL)) ||
        (request->kv.enabled && (result->kv_keys == NULL || result->kv_values == NULL)))
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate generation buffers.");
        goto cleanup;
    }

    cancelled = generation_cancelled(request, error);

    if (cancelled)
    {
        goto cleanup;
    }

    profiling_token_begin(0);
    token_range_open = true;
    profiling_begin("prefill");
    engine_etw_phase_begin(true, 0, -1, 0, request->prompt_count);
    profiling_begin("kernels execution");
    bool prefilled = gpu_decoder_prefill(decoder, request->prompt_ids, request->prompt_count, logits,
                                         request->inspect_logits ? inspect_prompt : NULL, result->prompt_logits, error);
    profiling_end();
    if (prefilled)
    {
        cache_tokens = request->prompt_count;
    }

    if (prefilled)
    {
        cache_trace_text(tokenizer, 0, request->prompt_ids, request->prompt_count);
    }

    if (prefilled)
    {
        prefilled = capture_kv(decoder, request, result, 0, request->prompt_count, error);
    }

    engine_etw_phase_end(prefilled, error, cache_tokens);
    profiling_end();

    if (!prefilled)
    {
        goto cleanup;
    }

    for (;;)
    {
        int token = -1;
        cancelled = generation_cancelled(request, error);

        if (cancelled)
        {
            goto cleanup;
        }

        if (trace)
        {
            memcpy(result->step_logits + (size_t)result->count * vocabulary, logits,
                   (size_t)vocabulary * sizeof(float));
        }

        bool details = engine_etw_generation_details_enabled();
        TokenLogits observed = {0};
        TokenLogits *top = request->inspect_logits ? &result->output_logits[result->count] : &observed;

        if (request->inspect_logits || details)
        {
            inspect_logits(top, logits);
        }

        bool forced = reasoning_end_due(request, &budget);
        SamplerDiagnostics diagnostics = {0};
        profiling_begin("sampling");

        if (details)
        {
            engine_etw_sampling_begin(result->count, request->prompt_count + result->count, forced);
        }

        bool selected = true;

        if (forced)
        {
            token = MODEL_THINK_END_TOKEN_ID;
        }
        else
        {
            selected = sampler_select(request->sampler, logits, vocabulary, &token, NULL, details ? &diagnostics : NULL,
                                      error);
        }

        if (selected)
        {
            profiling_selected_token(token);
        }

        profiling_end();

        if (details)
        {
            double raw_probability =
                selected ? exp((double)logits[token] - top->candidates[0].logit) * top->candidates[0].probability : 0;
            engine_etw_sampling_end(selected, token, selected ? logits[token] : 0, raw_probability,
                                    forced ? NULL : &diagnostics, error);
            if (selected)
            {
                for (int rank = 0; rank < GENERATION_LOGITS_TOP_COUNT; ++rank)
                {
                    const LogitCandidate *candidate = &top->candidates[rank];
                    engine_etw_token_candidate(rank + 1, candidate->token_id, candidate->logit, candidate->probability,
                                               diagnostics.candidate_probabilities[rank], candidate->token_id == token);
                    if (candidate->token_id != token && engine_etw_token_text_enabled())
                    {
                        const unsigned char *bytes;
                        size_t length;

                        if (tokenizer_token_bytes(tokenizer, candidate->token_id, &bytes, &length))
                        {
                            engine_etw_token_bytes(result->count, candidate->token_id, false, bytes, length);
                        }
                    }
                }
            }
        }

        if (!selected)
        {
            goto cleanup;
        }

        if (engine_etw_token_text_enabled())
        {
            const unsigned char *bytes;
            size_t length;

            if (tokenizer_token_bytes(tokenizer, token, &bytes, &length))
            {
                engine_etw_token_bytes(result->count, token, true, bytes, length);
            }
        }

        bool stopped = record_token(request, result, &budget, token);
        thinking_observe(request, result, &budget, token, forced, stopped, &thinking_open);
        engine_etw_token_selected(result->count - 1);
        profiling_end();
        token_range_open = false;

        if (thinking_tokens && !budget.active)
        {
            profiling_end();
            token_group_open = false;
            thinking_tokens = false;
        }

        if (stopped)
        {
            break;
        }

        if (!token_group_open)
        {
            profiling_begin("non-thinking-tokens");
            token_group_open = true;
        }

        /* Appending this token produces the next token's logits, so its work
           belongs to the next output position rather than the last sample. */
        profiling_token_begin(result->count);
        token_range_open = true;
        engine_etw_phase_begin(false, result->count, token, cache_tokens, 1);
        profiling_begin("kernels execution");
        bool appended = gpu_decoder_append(decoder, &token, 1, logits, error);
        profiling_end();

        if (appended)
        {
            cache_trace_text(tokenizer, cache_tokens, &token, 1);
            ++cache_tokens;
            appended = capture_kv(decoder, request, result, request->prompt_count + result->count - 1, 1, error);
        }

        engine_etw_phase_end(appended, error, cache_tokens);

        if (!appended)
        {
            goto cleanup;
        }
    }

    if (token_group_open)
    {
        profiling_end();
        token_group_open = false;
    }

    success = finish_result(tokenizer, request, result, error);

cleanup:
    if (thinking_open)
    {
        thinking_stop(result, &thinking_open, cancelled ? "cancelled" : "error", false);
    }

    if (!success)
    {
        profiling_mark(cancelled ? "generation.cancelled" : "generation.failed");
    }

    if (token_range_open)
    {
        profiling_end();
    }

    if (token_group_open)
    {
        profiling_end();
    }

    engine_etw_generation_end(success, cancelled, error, result->count, result->reasoning_tokens, result->finish_reason,
                              cache_tokens);
    free(logits);

    if (!success)
    {
        generation_result_free(result);
    }

    return success;
}

bool generation_run_cached(GpuDecoder *decoder, Tokenizer *tokenizer, const GenerationRequest *request, bool trace,
                           GenerationResult *result, char *error)
{
    profiling_begin(request->enable_thinking ? "generation[thinking=true]" : "generation[thinking=false]");
    bool success = generation_run_with_decoder(decoder, tokenizer, request, trace, result, error);
    profiling_end();

    return success;
}

bool generation_run(Model *model, Tokenizer *tokenizer, const GenerationRequest *request, bool trace,
                    GenerationResult *result, char *error)
{
    GpuDecoder *decoder = NULL;
    char cleanup_error[MODEL_ERROR_CAPACITY];
    memset(result, 0, sizeof(*result));
    profiling_begin("model.load");
    bool success = gpu_decoder_open(model, request->prompt_count + request->max_tokens, false, &decoder, error);

    if (!success)
    {
        profiling_mark("model.load.failed");
    }

    profiling_end();
    const bool generation_started = success;

    if (success)
    {
        profiling_begin(request->enable_thinking ? "generation[thinking=true]" : "generation[thinking=false]");
        success = generation_run_with_decoder(decoder, tokenizer, request, trace, result, error);
    }

    if (!gpu_decoder_close(decoder, success ? error : cleanup_error))
    {
        if (success)
        {
            profiling_mark("generation.failed");
        }

        success = false;
    }

    if (!success)
    {
        generation_result_free(result);
    }

    if (generation_started)
    {
        profiling_end();
    }

    return success;
}

#include "chat.h"

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <bcrypt.h>

#include "cJSON.h"
#include "json_input.h"

/* Native transcription of Qwen3-0.6B's
   tokenizer_config.json at c1899de289a04d12100db370d81485cdf75e47ca.
   History handling is independent of the mode-specific generation prefix. */

/* Borrowed text slice, preserving bytes after embedded NUL rather than relying
   on strlen. Storage belongs to parsed JSON or a static template literal. */
typedef struct
{
    const char *data;
    size_t length;
} ChatText;

/* Validated borrowed views of one history entry; absent reasoning is distinct
   from an explicitly present empty reasoning_content string. */
typedef struct
{
    ChatText role;
    ChatText content;
    ChatText reasoning;
    ChatText tool_id;
    const cJSON *calls;
} ChatMessage;

#define CHAT_LITERAL(text) (ChatText){text, sizeof(text) - 1}

static bool text_equals(ChatText text, const char *literal)
{
    size_t length = strlen(literal);

    return text.length == length && memcmp(text.data, literal, length) == 0;
}

static bool object_fields(const cJSON *object, const char *const *names, size_t count)
{
    if (!cJSON_IsObject(object))
    {
        return false;
    }

    unsigned int seen = 0;
    const cJSON *field;
    cJSON_ArrayForEach(field, object)
    {
        size_t index = 0;

        while (index < count && strcmp(field->string, names[index]) != 0)
        {
            ++index;
        }

        if (index == count || (seen & (1u << index)) != 0)
        {
            return false;
        }

        seen |= 1u << index;
    }

    return true;
}

static bool function_name(const cJSON *name)
{
    if (!cJSON_IsString(name))
    {
        return false;
    }

    size_t length = strlen(name->valuestring);

    return length > 0 && length <= 64 &&
           strspn(name->valuestring, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == length;
}

static bool json_object_text(const char *text)
{
    cJSON *object = cJSON_ParseWithOpts(text, NULL, true);
    bool valid = cJSON_IsObject(object) && json_numbers_valid(text);
    cJSON_Delete(object);

    return valid;
}

static bool history_calls(const cJSON *calls)
{
    if (!cJSON_IsArray(calls) || cJSON_GetArraySize(calls) < 1 || cJSON_GetArraySize(calls) > 128)
    {
        return false;
    }

    const char *const call_fields[] = {"id", "type", "function"};
    const char *const function_fields[] = {"name", "arguments"};
    const cJSON *call;
    cJSON_ArrayForEach(call, calls)
    {
        const cJSON *id = cJSON_GetObjectItemCaseSensitive(call, "id");
        const cJSON *type = cJSON_GetObjectItemCaseSensitive(call, "type");
        const cJSON *function = cJSON_GetObjectItemCaseSensitive(call, "function");
        const cJSON *arguments = cJSON_GetObjectItemCaseSensitive(function, "arguments");

        if (!object_fields(call, call_fields, 3) || !cJSON_IsString(id) || id->valuestring[0] == '\0' ||
            strlen(id->valuestring) > 128 || !cJSON_IsString(type) || strcmp(type->valuestring, "function") != 0 ||
            !object_fields(function, function_fields, 2) ||
            !function_name(cJSON_GetObjectItemCaseSensitive(function, "name")) || !cJSON_IsString(arguments) ||
            !json_object_text(arguments->valuestring))
        {
            return false;
        }

        for (const cJSON *previous = calls->child; previous != call; previous = previous->next)
        {
            if (strcmp(cJSON_GetObjectItemCaseSensitive(previous, "id")->valuestring, id->valuestring) == 0)
            {
                return false;
            }
        }
    }

    return true;
}

/* Consume all nested string/key lexemes in source order. Metadata cannot
   contain embedded NUL; message content/reasoning are measured separately. */
static bool metadata_strings(const cJSON *value, const char **cursor)
{
    if (cJSON_IsString(value))
    {
        return json_next_string_length(cursor) == strlen(value->valuestring);
    }

    if (cJSON_IsObject(value) || cJSON_IsArray(value))
    {
        const cJSON *child;
        cJSON_ArrayForEach(child, value)
        {
            if ((cJSON_IsObject(value) && json_next_string_length(cursor) != strlen(child->string)) ||
                !metadata_strings(child, cursor))
            {
                return false;
            }
        }
    }

    return true;
}

static bool read_messages(const cJSON *array, const char *json, ChatMessage *messages, char *error)
{
    const char *cursor = json;
    const cJSON *object;
    int index = 0;
    int pending_index = -1;
    int remaining = 0;
    cJSON_ArrayForEach(object, array)
    {
        ChatMessage *message = &messages[index];

        if (!cJSON_IsObject(object))
        {
            goto invalid;
        }

        unsigned int seen = 0;
        bool null_content = false;
        const cJSON *field;
        cJSON_ArrayForEach(field, object)
        {
            size_t key_length = json_next_string_length(&cursor);

            if (key_length == SIZE_MAX)
            {
                goto invalid;
            }

            ChatText key = {field->string, key_length};
            int kind = text_equals(key, "role")                ? 0
                       : text_equals(key, "content")           ? 1
                       : text_equals(key, "reasoning_content") ? 2
                       : text_equals(key, "tool_calls")        ? 3
                       : text_equals(key, "tool_call_id")      ? 4
                                                               : 5;
            if (kind == 5 || (seen & (1u << kind)) != 0)
            {
                goto invalid;
            }

            seen |= 1u << kind;

            if (kind == 3)
            {
                if (!metadata_strings(field, &cursor) || !history_calls(field))
                {
                    goto invalid;
                }

                message->calls = field;
                continue;
            }

            if (kind == 1 && cJSON_IsNull(field))
            {
                null_content = true;
                message->content = CHAT_LITERAL("");
                continue;
            }

            if (!cJSON_IsString(field))
            {
                goto invalid;
            }

            ChatText *value = NULL;

            if (kind == 0)
            {
                value = &message->role;
            }

            if (kind == 1)
            {
                value = &message->content;
            }

            if (kind == 2)
            {
                value = &message->reasoning;
            }

            if (kind == 4)
            {
                value = &message->tool_id;
            }

            value->length = json_next_string_length(&cursor);

            if (value->length == SIZE_MAX)
            {
                goto invalid;
            }

            value->data = field->valuestring;
        }

        bool assistant = text_equals(message->role, "assistant");
        bool tool = text_equals(message->role, "tool");

        if (assistant && message->calls != NULL && (seen & 2u) == 0)
        {
            message->content = CHAT_LITERAL("");
        }

        if (message->role.data == NULL || message->content.data == NULL ||
            (!text_equals(message->role, "system") && !text_equals(message->role, "user") && !assistant && !tool) ||
            (text_equals(message->role, "system") && index != 0) ||
            (object->next == NULL && !text_equals(message->role, "user") && !tool) ||
            (message->reasoning.data != NULL && !assistant) || (message->calls != NULL && !assistant) ||
            (null_content && (!assistant || message->calls == NULL)) || (message->tool_id.data != NULL && !tool))
        {
            goto invalid;
        }

        if (tool)
        {
            if (pending_index < 0 || remaining == 0 || message->tool_id.data == NULL || message->tool_id.length == 0)
            {
                goto invalid;
            }

            bool matched = false;
            const cJSON *call;
            cJSON_ArrayForEach(call, messages[pending_index].calls)
            {
                if (text_equals(message->tool_id, cJSON_GetObjectItemCaseSensitive(call, "id")->valuestring))
                {
                    matched = true;
                }
            }

            for (int previous = pending_index + 1; previous < index; ++previous)
            {
                if (messages[previous].tool_id.length == message->tool_id.length &&
                    memcmp(messages[previous].tool_id.data, message->tool_id.data, message->tool_id.length) == 0)
                {
                    goto invalid;
                }
            }

            if (!matched)
            {
                goto invalid;
            }

            --remaining;
        }
        else
        {
            if (remaining != 0)
            {
                goto invalid;
            }

            if (message->calls != NULL)
            {
                pending_index = index;
                remaining = cJSON_GetArraySize(message->calls);
            }
        }

        ++index;
    }

    if (remaining != 0)
    {
        goto invalid;
    }

    return true;

invalid:
    snprintf(error, TOKENIZER_ERROR_CAPACITY,
             "Invalid chat message %d: require string role/content, "
             "initial-only system and final user or tool. Assistant content may be null with valid "
             "function tool_calls; each call requires exactly one matching tool_call_id result "
             "before the next user/assistant turn. Unknown/duplicate fields are unsupported.",
             index);
    return false;
}

static const char *find_text(ChatText text, const char *needle)
{
    size_t length = strlen(needle);

    for (size_t offset = 0; offset + length <= text.length; ++offset)
    {
        if (memcmp(text.data + offset, needle, length) == 0)
        {
            return text.data + offset;
        }
    }

    return NULL;
}

static void trim_leading_newlines(ChatText *text)
{
    while (text->length > 0 && *text->data == '\n')
    {
        ++text->data;
        --text->length;
    }
}

static void trim_trailing_newlines(ChatText *text)
{
    while (text->length > 0 && text->data[text->length - 1] == '\n')
    {
        --text->length;
    }
}

/* Reproduce the pinned template's split of historical assistant reasoning.
   Adjust borrowed slices only; an explicit reasoning field suppresses tag parsing. */
static void assistant_history(const ChatMessage *message, ChatText *answer, ChatText *reasoning)
{
    /* A present string field, even empty, suppresses inline-tag extraction. */
    if (message->reasoning.data != NULL)
    {
        return;
    }

    const char *closing = find_text(*answer, "</think>");

    if (closing == NULL)
    {
        return;
    }

    *reasoning = (ChatText){answer->data, (size_t)(closing - answer->data)};
    trim_trailing_newlines(reasoning);
    const char *reasoning_end = reasoning->data + reasoning->length;
    const char *opening;

    while ((opening = find_text(*reasoning, "<think>")) != NULL)
    {
        reasoning->data = opening + 7;
        reasoning->length = (size_t)(reasoning_end - reasoning->data);
    }

    trim_leading_newlines(reasoning);
    /* The template takes reasoning before the FIRST closing tag (after its
       last opening tag), but answer content after the LAST closing tag. */
    const char *end = answer->data + answer->length;
    do
    {
        answer->data = closing + 8;
        answer->length = (size_t)(end - answer->data);
        closing = find_text(*answer, "</think>");
    } while (closing != NULL);
    trim_leading_newlines(answer);
}

static bool append_prompt(char *prompt, size_t *length, ChatText text)
{
    if (text.length > TOKENIZER_TEXT_LIMIT - *length)
    {
        return false;
    }

    memcpy(prompt + *length, text.data, text.length);
    *length += text.length;

    return true;
}

static bool is_tool_response_text(ChatText text)
{
    return text.length >= 31 && memcmp(text.data, "<tool_response>", 15) == 0 &&
           memcmp(text.data + text.length - 16, "</tool_response>", 16) == 0;
}

static bool read_tools(const cJSON *tools, const cJSON *choice, cJSON **enabled, char *error)
{
    snprintf(error, TOKENIZER_ERROR_CAPACITY,
             "Invalid tools: require at most 128 unique function "
             "definitions with ASCII names [A-Za-z0-9_-] of length 1..64, optional string description, "
             "object parameters, and strict absent or false.");
    if (tools != NULL)
    {
        if (!cJSON_IsArray(tools) || cJSON_GetArraySize(tools) > 128)
        {
            return false;
        }

        const char *const tool_fields[] = {"type", "function"};
        const char *const function_fields[] = {"name", "description", "parameters", "strict"};
        const cJSON *tool;
        cJSON_ArrayForEach(tool, tools)
        {
            const cJSON *type = cJSON_GetObjectItemCaseSensitive(tool, "type");
            const cJSON *function = cJSON_GetObjectItemCaseSensitive(tool, "function");
            const cJSON *name = cJSON_GetObjectItemCaseSensitive(function, "name");
            const cJSON *description = cJSON_GetObjectItemCaseSensitive(function, "description");
            const cJSON *parameters = cJSON_GetObjectItemCaseSensitive(function, "parameters");
            const cJSON *strict = cJSON_GetObjectItemCaseSensitive(function, "strict");
            const cJSON *parameter_type = cJSON_GetObjectItemCaseSensitive(parameters, "type");

            if (!object_fields(tool, tool_fields, 2) || !cJSON_IsString(type) ||
                strcmp(type->valuestring, "function") != 0 || !object_fields(function, function_fields, 4) ||
                !function_name(name) || (description != NULL && !cJSON_IsString(description)) ||
                (parameters != NULL && !cJSON_IsObject(parameters)) ||
                (parameter_type != NULL &&
                 (!cJSON_IsString(parameter_type) || strcmp(parameter_type->valuestring, "object") != 0)) ||
                (strict != NULL && !cJSON_IsFalse(strict)))
            {
                return false;
            }

            for (const cJSON *previous = tools->child; previous != tool; previous = previous->next)
            {
                const cJSON *previous_function = cJSON_GetObjectItemCaseSensitive(previous, "function");

                if (strcmp(cJSON_GetObjectItemCaseSensitive(previous_function, "name")->valuestring,
                           name->valuestring) == 0)
                {
                    return false;
                }
            }
        }
    }

    if (choice != NULL && (!cJSON_IsString(choice) ||
                           (strcmp(choice->valuestring, "auto") != 0 && strcmp(choice->valuestring, "none") != 0)))
    {
        snprintf(error, TOKENIZER_ERROR_CAPACITY,
                 "Unsupported tool_choice: only auto and none are supported; "
                 "required/named choices need constrained decoding.");
        return false;
    }

    if (cJSON_GetArraySize(tools) > 0 && (choice == NULL || strcmp(choice->valuestring, "auto") == 0))
    {
        *enabled = cJSON_Duplicate(tools, true);

        if (*enabled == NULL)
        {
            snprintf(error, TOKENIZER_ERROR_CAPACITY, "Cannot allocate tool definitions.");

            return false;
        }
    }

    return true;
}

/* Match the template's tojson spacing without inserting spaces into strings. */
static bool append_definition(char *output, size_t *written, const cJSON *definition)
{
    char *json = cJSON_PrintUnformatted(definition);

    if (json == NULL)
    {
        return false;
    }

    bool quoted = false, escaped = false, success = true;

    for (const char *cursor = json; *cursor != '\0' && success; ++cursor)
    {
        char byte = *cursor;
        success = append_prompt(output, written, (ChatText){cursor, 1});

        if (quoted)
        {
            if (escaped)
            {
                escaped = false;
            }
            else if (byte == '\\')
            {
                escaped = true;
            }
            else if (byte == '"')
            {
                quoted = false;
            }
        }
        else if (byte == '"')
        {
            quoted = true;
        }
        else if (byte == ':' || byte == ',')
        {
            success = success && append_prompt(output, written, CHAT_LITERAL(" "));
        }
    }

    cJSON_free(json);

    return success;
}

static bool append_tool_header(char *output, size_t *written, const cJSON *tools, const ChatMessage *first)
{
    if (!append_prompt(output, written, CHAT_LITERAL("<|im_start|>system\n")))
    {
        return false;
    }

    if (text_equals(first->role, "system") &&
        (!append_prompt(output, written, first->content) || !append_prompt(output, written, CHAT_LITERAL("\n\n"))))
    {
        return false;
    }

    if (!append_prompt(
            output, written,
            CHAT_LITERAL("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")))
    {
        return false;
    }

    const cJSON *tool;
    cJSON_ArrayForEach(tool, tools)
    {
        if (!append_prompt(output, written, CHAT_LITERAL("\n")) || !append_definition(output, written, tool))
        {
            return false;
        }
    }

    return append_prompt(
        output, written,
        CHAT_LITERAL("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                     "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                     "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n"));
}

static bool append_history_calls(char *output, size_t *written, const ChatMessage *message, ChatText content)
{
    const cJSON *call;
    cJSON_ArrayForEach(call, message->calls)
    {
        const cJSON *function = cJSON_GetObjectItemCaseSensitive(call, "function");
        const char *name = cJSON_GetObjectItemCaseSensitive(function, "name")->valuestring;
        const char *arguments = cJSON_GetObjectItemCaseSensitive(function, "arguments")->valuestring;

        if (((call != message->calls->child || content.length > 0) &&
             !append_prompt(output, written, CHAT_LITERAL("\n"))) ||
            !append_prompt(output, written, CHAT_LITERAL("<tool_call>\n{\"name\": \"")) ||
            !append_prompt(output, written, (ChatText){name, strlen(name)}) ||
            !append_prompt(output, written, CHAT_LITERAL("\", \"arguments\": ")) ||
            !append_prompt(output, written, (ChatText){arguments, strlen(arguments)}) ||
            !append_prompt(output, written, CHAT_LITERAL("}\n</tool_call>")))
        {
            return false;
        }
    }

    return true;
}

void chat_prompt_free(ChatPrompt *prompt)
{
    free(prompt->text);
    cJSON_Delete(prompt->tools);
    memset(prompt, 0, sizeof(*prompt));
}

bool chat_format(const char *json, size_t length, bool enable_thinking, const cJSON *tools, const cJSON *tool_choice,
                 ChatPrompt *prompt, char *error)
{
    memset(prompt, 0, sizeof(*prompt));
    cJSON *array = length <= TOKENIZER_TEXT_LIMIT && json_utf8_valid(json, length)
                       ? cJSON_ParseWithLengthOpts(json, length + 1, NULL, true)
                       : NULL;
    if (!cJSON_IsArray(array) || cJSON_GetArraySize(array) == 0)
    {
        cJSON_Delete(array);
        snprintf(error, TOKENIZER_ERROR_CAPACITY,
                 "Invalid chat JSON: require a nonempty messages array "
                 "in valid UTF-8, at most 1 MiB.");
        return false;
    }

    int count = cJSON_GetArraySize(array);
    ChatMessage *messages = calloc((size_t)count, sizeof(ChatMessage));
    char *output = malloc(TOKENIZER_TEXT_LIMIT + 1);
    bool success = false;

    if (output == NULL || messages == NULL)
    {
        snprintf(error, TOKENIZER_ERROR_CAPACITY, "Cannot allocate chat messages or prompt.");
        goto cleanup;
    }

    if (!read_messages(array, json, messages, error))
    {
        goto cleanup;
    }

    if (!read_tools(tools, tool_choice, &prompt->tools, error))
    {
        goto cleanup;
    }

    size_t written = 0;

    if (prompt->tools != NULL && !append_tool_header(output, &written, prompt->tools, messages))
    {
        goto too_long;
    }

    int last_query_index = count - 1;

    for (int index = 0; index < count; ++index)
    {
        if (text_equals(messages[index].role, "user") && !is_tool_response_text(messages[index].content))
        {
            last_query_index = index;
        }
    }

    for (int index = 0; index < count; ++index)
    {
        const ChatMessage *message = &messages[index];

        if (prompt->tools != NULL && index == 0 && text_equals(message->role, "system"))
        {
            continue;
        }

        if (text_equals(message->role, "tool"))
        {
            if ((index == 0 || !text_equals(messages[index - 1].role, "tool")) &&
                !append_prompt(output, &written, CHAT_LITERAL("<|im_start|>user")))
            {
                goto too_long;
            }

            if (!append_prompt(output, &written, CHAT_LITERAL("\n<tool_response>\n")) ||
                !append_prompt(output, &written, message->content) ||
                !append_prompt(output, &written, CHAT_LITERAL("\n</tool_response>")) ||
                ((index == count - 1 || !text_equals(messages[index + 1].role, "tool")) &&
                 !append_prompt(output, &written, CHAT_LITERAL("<|im_end|>\n"))))
            {
                goto too_long;
            }

            continue;
        }

        ChatText answer = message->content;
        ChatText reasoning = message->reasoning.data == NULL ? CHAT_LITERAL("") : message->reasoning;

        if (text_equals(message->role, "assistant"))
        {
            assistant_history(message, &answer, &reasoning);
        }

        bool retain_reasoning = index > last_query_index && reasoning.length != 0;

        if (retain_reasoning)
        {
            /* Test truthiness before strip: a field containing only LFs still
               emits the empty thinking block. Spaces and CRs are never stripped. */
            trim_leading_newlines(&reasoning);
            trim_trailing_newlines(&reasoning);
            trim_leading_newlines(&answer);
        }

        if (!append_prompt(output, &written, CHAT_LITERAL("<|im_start|>")) ||
            !append_prompt(output, &written, message->role) || !append_prompt(output, &written, CHAT_LITERAL("\n")) ||
            (retain_reasoning && (!append_prompt(output, &written, CHAT_LITERAL("<think>\n")) ||
                                  !append_prompt(output, &written, reasoning) ||
                                  !append_prompt(output, &written, CHAT_LITERAL("\n</think>\n\n")))) ||
            !append_prompt(output, &written, answer) || !append_history_calls(output, &written, message, answer) ||
            !append_prompt(output, &written, CHAT_LITERAL("<|im_end|>\n")))
        {
            goto too_long;
        }
    }

    if (!append_prompt(output, &written, CHAT_LITERAL("<|im_start|>assistant\n")) ||
        (!enable_thinking && !append_prompt(output, &written, CHAT_LITERAL("<think>\n\n</think>\n\n"))))
    {
        goto too_long;
    }

    output[written] = '\0';
    prompt->text = output;
    prompt->length = written;
    output = NULL;
    success = true;
    goto cleanup;

too_long:
    snprintf(error, TOKENIZER_ERROR_CAPACITY, "Formatted chat prompt exceeds 1 MiB.");
cleanup:
    free(output);
    free(messages);
    cJSON_Delete(array);

    if (!success)
    {
        chat_prompt_free(prompt);
    }

    return success;
}

static bool known_function(const cJSON *tools, const char *name)
{
    const cJSON *tool;
    cJSON_ArrayForEach(tool, tools)
    {
        const cJSON *function = cJSON_GetObjectItemCaseSensitive(tool, "function");

        if (strcmp(cJSON_GetObjectItemCaseSensitive(function, "name")->valuestring, name) == 0)
        {
            return true;
        }
    }

    return false;
}

static cJSON *generated_call(const char *name, const char *arguments, size_t length)
{
    unsigned char random[16];

    if (BCryptGenRandom(NULL, random, sizeof(random), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
    {
        return NULL;
    }

    char id[38] = "call_";

    for (size_t index = 0; index < sizeof(random); ++index)
    {
        snprintf(id + 5 + index * 2, 3, "%02x", random[index]);
    }

    char *text = malloc(length + 1);

    if (text == NULL)
    {
        return NULL;
    }

    memcpy(text, arguments, length);
    text[length] = '\0';
    cJSON *call = cJSON_CreateObject();
    cJSON *function = call == NULL ? NULL : cJSON_AddObjectToObject(call, "function");
    bool success = function != NULL && cJSON_AddStringToObject(call, "id", id) != NULL &&
                   cJSON_AddStringToObject(call, "type", "function") != NULL &&
                   cJSON_AddStringToObject(function, "name", name) != NULL &&
                   cJSON_AddStringToObject(function, "arguments", text) != NULL;
    free(text);

    if (!success)
    {
        cJSON_Delete(call);

        return NULL;
    }

    return call;
}

bool chat_parse_tool_calls(const cJSON *tools, char *content, size_t *length, cJSON **calls, char *error)
{
    *calls = NULL;

    if (tools == NULL)
    {
        return true;
    }

    ChatText remaining = {content, *length};
    char *plain = NULL;
    size_t written = 0;
    cJSON *parsed = NULL;
    const char *opening;

    while ((opening = find_text(remaining, "<tool_call>")) != NULL)
    {
        if (parsed == NULL)
        {
            parsed = cJSON_CreateArray();
            plain = malloc(*length + 1);

            if (parsed == NULL || plain == NULL)
            {
                goto allocation_failed;
            }
        }

        size_t prefix = (size_t)(opening - remaining.data);
        memcpy(plain + written, remaining.data, prefix);
        written += prefix;
        const char *body = opening + 11;
        size_t available = (size_t)(content + *length - body);
        const char *end = NULL;
        cJSON *object = cJSON_ParseWithLengthOpts(body, available, &end, false);
        const char *const fields[] = {"name", "arguments"};
        const cJSON *name = cJSON_GetObjectItemCaseSensitive(object, "name");
        const cJSON *arguments = cJSON_GetObjectItemCaseSensitive(object, "arguments");
        bool valid = object_fields(object, fields, 2) && function_name(name) && cJSON_IsObject(arguments);
        /* Validate key/name NULs without rejecting escaped NUL inside arguments,
           whose original JSON is preserved rather than reprinted. */
        const char *argument_start = NULL;
        size_t argument_length = 0;

        if (valid)
        {
            const char *name_start = NULL;
            size_t name_length = 0;
            valid = json_member_span(body, (size_t)(end - body), object, name, &name_start, &name_length) &&
                    json_next_string_length(&name_start) == strlen(name->valuestring) &&
                    known_function(tools, name->valuestring) &&
                    json_member_span(body, (size_t)(end - body), object, arguments, &argument_start, &argument_length);
        }

        char *body_copy = NULL;

        if (valid)
        {
            size_t bytes = (size_t)(end - body);
            body_copy = malloc(bytes + 1);

            if (body_copy == NULL)
            {
                cJSON_Delete(object);
                goto allocation_failed;
            }

            memcpy(body_copy, body, bytes);
            body_copy[bytes] = '\0';
            valid = json_numbers_valid(body_copy);
            free(body_copy);
        }
        while (valid && end < content + *length && strchr(" \t\r\n", *end) != NULL)
        {
            ++end;
        }

        valid = valid && (size_t)(content + *length - end) >= 12 && memcmp(end, "</tool_call>", 12) == 0;

        if (!valid || cJSON_GetArraySize(parsed) == 128)
        {
            cJSON_Delete(object);
            cJSON_Delete(parsed);
            free(plain);

            return true;
        }

        cJSON *call = generated_call(name->valuestring, argument_start, argument_length);
        cJSON_Delete(object);

        if (call == NULL)
        {
            goto allocation_failed;
        }

        if (!cJSON_AddItemToArray(parsed, call))
        {
            cJSON_Delete(call);
            goto allocation_failed;
        }

        remaining.data = end + 12;
        remaining.length = (size_t)(content + *length - remaining.data);
    }

    if (parsed != NULL)
    {
        memcpy(plain + written, remaining.data, remaining.length);
        written += remaining.length;
        memcpy(content, plain, written);
        content[written] = '\0';
        *length = written;
        *calls = parsed;
    }

    free(plain);

    return true;

allocation_failed:
    cJSON_Delete(parsed);
    free(plain);
    snprintf(error, TOKENIZER_ERROR_CAPACITY, "Cannot allocate or identify generated tool calls.");

    return false;
}

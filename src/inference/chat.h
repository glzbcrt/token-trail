#ifndef INFERENCE_CHAT_H
#define INFERENCE_CHAT_H

#include "tokenizer.h"
#include "cJSON.h"

typedef struct {
    char *text;
    size_t length;
    cJSON *tools;
} ChatPrompt;

/* Render the pinned Qwen3 template and validate function tools, auto/none choice,
   and correlated tool history. JSON is a terminated UTF-8 messages array.
   The result owns text and enabled tools; failure leaves it empty. Rendering
   preserves content bytes (including escaped NUL); NFC belongs to encoding. */
bool chat_format(const char *json, size_t length, bool enable_thinking,
                 const cJSON *tools, const cJSON *tool_choice, ChatPrompt *prompt, char *error);
void chat_prompt_free(ChatPrompt *prompt);

/* Extract complete known-function calls from assistant-visible, EOS-completed
   content, removing only their markup in place. Malformed/unknown calls leave
   the entire text unchanged and return no executable calls. Only allocation or
   system RNG failure returns false. The caller owns the returned JSON array. */
bool chat_parse_tool_calls(const cJSON *tools, char *content, size_t *length,
                           cJSON **calls, char *error);

#endif

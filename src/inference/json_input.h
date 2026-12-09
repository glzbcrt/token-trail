#ifndef INFERENCE_JSON_INPUT_H
#define INFERENCE_JSON_INPUT_H

#include <stdbool.h>
#include <stddef.h>
#include "cJSON.h"
#include "sampler.h"

/* Supplements cJSON's structural parsing with strict JSON number lexemes and
   conversion checks. Call only after a successful parse of terminated input. */
bool json_numbers_valid(const char *input);
/* Require UTF-8 JSON source bytes without unescaped control characters. */
bool json_utf8_valid(const char *input, size_t length);
/* Require a finite JSON number with no fractional part in inclusive bounds. */
bool json_integer_range(const cJSON *value, double minimum, double maximum);

/* Measure the next decoded string in successfully parsed JSON and advance past
   its closing quote. Unlike strlen(cJSON strings), this preserves embedded NUL.
   The caller must follow source order and validate the next value is a string. */
size_t json_next_string_length(const char **cursor);

/* Locate an original member value in an already parsed JSON object. The span
   borrows input and preserves escapes/bytes that cJSON reprinting would lose. */
bool json_member_span(const char *json, size_t length, const cJSON *object,
                      const cJSON *member, const char **start, size_t *bytes);

/* Apply supplied sampling fields to initialized defaults. The enclosing request
   validates its allowed/duplicate keys and original JSON bytes separately.
   sampler_open subsequently validates temperature/top-p numerical ranges. */
bool json_sampling_options(const cJSON *object, SamplingSettings *settings,
                           uint32_t *seed, bool *has_seed);

#endif

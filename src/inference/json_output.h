#ifndef INFERENCE_JSON_OUTPUT_H
#define INFERENCE_JSON_OUTPUT_H

#include <stdbool.h>
#include <stddef.h>
#include "cJSON.h"

/* Consumes item on success and failure; success transfers it to object. */
bool add_json(cJSON *object, const char *name, cJSON *item);
/* Returns an owned cJSON value, released with cJSON_Delete or transferred into
   an owning JSON tree. text is borrowed and may contain embedded NUL. */
cJSON *json_text(const char *text, size_t length);

#endif

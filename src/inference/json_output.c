#include "json_output.h"

#include <stdlib.h>
#include <string.h>

bool add_json(cJSON *object, const char *name, cJSON *item)
{
    if (item == NULL)
    {
        return false;
    }

    if (!cJSON_AddItemToObject(object, name, item))
    {
        cJSON_Delete(item);

        return false;
    }

    return true;
}

cJSON *json_text(const char *text, size_t length)
{
    /* cJSON's string API stops at NUL. Quote a length-delimited UTF-8 string
       ourselves so byte token 0 and all other JSON controls survive decoding. */
    char *quoted = malloc(length * 6 + 3);

    if (quoted == NULL)
    {
        return NULL;
    }

    static const char hex[] = "0123456789abcdef";
    size_t output = 0;
    quoted[output++] = '"';

    for (size_t index = 0; index < length; ++index)
    {
        unsigned char byte = (unsigned char)text[index];

        if (byte < 0x20)
        {
            memcpy(quoted + output, "\\u00", 4);
            output += 4;
            quoted[output++] = hex[byte >> 4];
            quoted[output++] = hex[byte & 15];
        }
        else
        {
            if (byte == '"' || byte == '\\')
            {
                quoted[output++] = '\\';
            }

            quoted[output++] = (char)byte;
        }
    }

    quoted[output++] = '"';
    quoted[output] = '\0';
    cJSON *value = cJSON_CreateRaw(quoted);
    free(quoted);

    return value;
}

#include "json_input.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "utf8proc.h"

size_t json_next_string_length(const char **cursor)
{
    const char *input = *cursor;

    while (*input != '"')
    {
        ++input;
    }

    ++input;
    size_t length = 0;

    while (*input != '"')
    {
        if ((unsigned char)*input < 0x20)
        {
            return SIZE_MAX;
        }

        if (*input++ != '\\')
        {
            ++length;
        }
        else if (*input != 'u')
        {
            ++input;
            ++length;
        }
        else
        {
            unsigned int codepoint = 0;
            ++input;

            for (int digit = 0; digit < 4; ++digit)
            {
                unsigned char byte = (unsigned char)*input++;
                unsigned int value = byte <= '9' ? byte - '0' : (byte <= 'F' ? byte - 'A' + 10 : byte - 'a' + 10);
                codepoint = codepoint * 16 + value;
            }

            if (codepoint >= 0xD800 && codepoint <= 0xDBFF)
            {
                input += 6; /* cJSON already validated the low-surrogate escape. */
                length += 4;
            }
            else
            {
                length += codepoint < 0x80 ? 1 : (codepoint < 0x800 ? 2 : 3);
            }
        }
    }

    *cursor = input + 1;

    return length;
}

bool json_utf8_valid(const char *input, size_t length)
{
    for (size_t offset = 0; offset < length;)
    {
        utf8proc_int32_t codepoint;
        utf8proc_ssize_t used =
            utf8proc_iterate((const utf8proc_uint8_t *)input + offset, (utf8proc_ssize_t)(length - offset), &codepoint);
        if (used <= 0 || (codepoint < 0x20 && codepoint != '\t' && codepoint != '\r' && codepoint != '\n'))
        {
            return false;
        }

        offset += (size_t)used;
    }

    return true;
}

bool json_numbers_valid(const char *input)
{
    /* strtod alone accepts non-JSON forms such as 01/1. and silently
       underflows tiny positive temperatures to greedy zero. */
    while (*input != '\0')
    {
        if (*input == '"')
        {
            ++input;

            while (*input != '"')
            {
                if (*input++ == '\\')
                {
                    ++input;
                }
            }

            ++input;
        }
        else if (*input == '-' || (*input >= '0' && *input <= '9'))
        {
            const char *start = input;

            if (*input == '-')
            {
                ++input;
            }

            if (*input == '0')
            {
                ++input;
            }
            else
            {
                if (*input < '1' || *input > '9')
                {
                    return false;
                }
                while (*input >= '0' && *input <= '9')
                {
                    ++input;
                }
            }

            if (*input == '.')
            {
                ++input;

                if (*input < '0' || *input > '9')
                {
                    return false;
                }
                while (*input >= '0' && *input <= '9')
                {
                    ++input;
                }
            }

            if (*input == 'e' || *input == 'E')
            {
                ++input;

                if (*input == '+' || *input == '-')
                {
                    ++input;
                }

                if (*input < '0' || *input > '9')
                {
                    return false;
                }
                while (*input >= '0' && *input <= '9')
                {
                    ++input;
                }
            }

            if (*input != '\0' && strchr(" \t\r\n,]}", *input) == NULL)
            {
                return false;
            }

            errno = 0;
            double value = strtod(start, NULL);

            if (!isfinite(value) || (errno == ERANGE && value == 0))
            {
                return false;
            }
        }
        else
        {
            if ((unsigned char)*input < 0x20 && strchr(" \t\r\n", *input) == NULL)
            {
                return false;
            }

            ++input;
        }
    }

    return true;
}

bool json_integer_range(const cJSON *value, double minimum, double maximum)
{
    return cJSON_IsNumber(value) && isfinite(value->valuedouble) && value->valuedouble >= minimum &&
           value->valuedouble <= maximum && floor(value->valuedouble) == value->valuedouble;
}

bool json_member_span(const char *json, size_t length, const cJSON *object, const cJSON *member, const char **start,
                      size_t *bytes)
{
    const char *cursor = json;
    const cJSON *field;
    cJSON_ArrayForEach(field, object)
    {
        while (*cursor != '"')
        {
            ++cursor;
        }

        ++cursor;

        while (*cursor != '"')
        {
            if (*cursor == '\\')
            {
                if (memcmp(cursor, "\\u0000", 6) == 0)
                {
                    return false;
                }

                ++cursor;
            }

            ++cursor;
        }

        ++cursor;

        while (*cursor != ':')
        {
            ++cursor;
        }

        ++cursor;

        while (strchr(" \t\r\n", *cursor) != NULL && *cursor != '\0')
        {
            ++cursor;
        }

        const char *end = NULL;
        cJSON *value = cJSON_ParseWithLengthOpts(cursor, length - (size_t)(cursor - json), &end, false);

        if (value == NULL)
        {
            return false;
        }

        cJSON_Delete(value);

        if (field == member)
        {
            *start = cursor;
            *bytes = (size_t)(end - cursor);

            return true;
        }

        cursor = end;
    }

    return false;
}

bool json_sampling_options(const cJSON *object, SamplingSettings *settings, uint32_t *seed, bool *has_seed)
{
    const cJSON *temperature = cJSON_GetObjectItemCaseSensitive(object, "temperature");
    const cJSON *top_k = cJSON_GetObjectItemCaseSensitive(object, "top_k");
    const cJSON *top_p = cJSON_GetObjectItemCaseSensitive(object, "top_p");
    const cJSON *seed_field = cJSON_GetObjectItemCaseSensitive(object, "seed");

    if ((temperature != NULL && !cJSON_IsNumber(temperature)) || (top_p != NULL && !cJSON_IsNumber(top_p)) ||
        (top_k != NULL && !json_integer_range(top_k, 0, INT_MAX)) ||
        (seed_field != NULL && !json_integer_range(seed_field, 0, UINT32_MAX)))
    {
        return false;
    }

    if (temperature != NULL)
    {
        settings->temperature = temperature->valuedouble;
    }

    if (top_k != NULL)
    {
        settings->top_k = (int)top_k->valuedouble;
    }

    if (top_p != NULL)
    {
        settings->top_p = top_p->valuedouble;
    }

    *has_seed = seed_field != NULL;
    *seed = seed_field == NULL ? 0 : (uint32_t)seed_field->valuedouble;

    return true;
}

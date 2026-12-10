#include "tokenizer.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cJSON.h"
#include "oniguruma.h"
#include "utf8proc.h"
#include "windows_utf8.h"

#define PRETOKEN_PATTERN                                                                                               \
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"                                               \
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

/* Vocabulary entry: spelling is borrowed from asset JSON; bytes is an owned
   decoded fragment that need not be a complete UTF-8 character by itself. */
typedef struct
{
    const char *spelling;
    unsigned char *bytes;
    size_t length;
    bool special;
    bool added;
} Token;

/* One BPE rule. Its array index is merge rank; these fields are vocabulary IDs. */
typedef struct
{
    int left;
    int right;
    int result;
} Merge;

/* Owns asset JSON, decoded entries, lookup tables, merge rules and compiled regex.
   Open-addressed slots store index + 1, reserving zero for an empty slot. */
struct Tokenizer
{
    cJSON *asset;
    Token *tokens;
    int *vocabulary_slots;
    size_t vocabulary_capacity;
    Merge *merges;
    int *merge_slots;
    size_t merge_capacity;
    int byte_ids[TOKENIZER_BYTE_COUNT];
    int *added_ids;
    int added_count;
    OnigRegex regex;
};

static bool fail(char *error, const char *message)
{
    snprintf(error, TOKENIZER_ERROR_CAPACITY, "%s", message);

    return false;
}

static const cJSON *field(const cJSON *object, const char *name)
{
    return cJSON_GetObjectItemCaseSensitive(object, name);
}

static bool string_is(const cJSON *object, const char *name, const char *expected)
{
    const cJSON *value = field(object, name);

    return cJSON_IsString(value) && strcmp(value->valuestring, expected) == 0;
}

static bool integer(const cJSON *value, int *result)
{
    if (!cJSON_IsNumber(value) || !isfinite(value->valuedouble) || value->valuedouble < 0 ||
        value->valuedouble >= TOKENIZER_ID_LIMIT || floor(value->valuedouble) != value->valuedouble)
    {
        return false;
    }

    *result = (int)value->valuedouble;

    return true;
}

static bool valid_utf8(const char *text, size_t length)
{
    size_t position = 0;

    while (position < length)
    {
        utf8proc_int32_t codepoint;
        utf8proc_ssize_t used = utf8proc_iterate((const utf8proc_uint8_t *)text + position,
                                                 (utf8proc_ssize_t)(length - position), &codepoint);
        if (used <= 0)
        {
            return false;
        }

        position += (size_t)used;
    }

    return true;
}

static size_t hash_string(const char *text)
{
    uint64_t hash = HASH_FNV1A_OFFSET;

    for (const unsigned char *cursor = (const unsigned char *)text; *cursor; ++cursor)
    {
        hash = (hash ^ *cursor) * HASH_FNV1A_PRIME;
    }

    return (size_t)hash;
}

static size_t hash_pair(int left, int right)
{
    uint64_t key = ((uint64_t)(unsigned int)left << 32) | (unsigned int)right;
    key = (key ^ (key >> SPLITMIX64_SHIFT_1)) * SPLITMIX64_MULTIPLIER_1;
    key = (key ^ (key >> SPLITMIX64_SHIFT_2)) * SPLITMIX64_MULTIPLIER_2;

    return (size_t)(key ^ (key >> SPLITMIX64_SHIFT_3));
}

static size_t table_capacity(int count)
{
    size_t capacity = TOKENIZER_MIN_TABLE_CAPACITY;

    while (capacity < (size_t)count * 2)
    {
        capacity *= 2;
    }

    return capacity;
}

static bool unique_object_keys(const cJSON *value)
{
    if (cJSON_IsObject(value))
    {
        size_t capacity = table_capacity(cJSON_GetArraySize(value));
        const cJSON **slots = calloc(capacity, sizeof(cJSON *));

        if (slots == NULL)
        {
            return false;
        }

        for (const cJSON *item = value->child; item != NULL; item = item->next)
        {
            size_t slot = hash_string(item->string) & (capacity - 1);

            while (slots[slot] != NULL)
            {
                if (strcmp(slots[slot]->string, item->string) == 0)
                {
                    free(slots);

                    return false;
                }

                slot = (slot + 1) & (capacity - 1);
            }

            slots[slot] = item;
        }

        free(slots);
    }

    for (const cJSON *item = value->child; item != NULL; item = item->next)
    {
        if (!unique_object_keys(item))
        {
            return false;
        }
    }

    return true;
}

static int vocabulary_lookup(const Tokenizer *tokenizer, const char *spelling)
{
    size_t slot = hash_string(spelling) & (tokenizer->vocabulary_capacity - 1);

    while (tokenizer->vocabulary_slots[slot] != 0)
    {
        int id = tokenizer->vocabulary_slots[slot] - 1;

        if (strcmp(tokenizer->tokens[id].spelling, spelling) == 0)
        {
            return id;
        }

        slot = (slot + 1) & (tokenizer->vocabulary_capacity - 1);
    }

    return -1;
}

static int merge_lookup(const Tokenizer *tokenizer, int left, int right)
{
    size_t slot = hash_pair(left, right) & (tokenizer->merge_capacity - 1);

    while (tokenizer->merge_slots[slot] != 0)
    {
        int rank = tokenizer->merge_slots[slot] - 1;
        const Merge *merge = &tokenizer->merges[rank];

        if (merge->left == left && merge->right == right)
        {
            return rank;
        }

        slot = (slot + 1) & (tokenizer->merge_capacity - 1);
    }

    return -1;
}

static bool direct_byte(int byte)
{
    /* GPT-2's byte alphabet keeps ASCII !..~, Latin-1 U+00A1..U+00AC,
       and U+00AE..U+00FF direct; the remaining octets are remapped. */
    return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
}

static int byte_codepoint(int byte)
{
    if (direct_byte(byte))
    {
        return byte;
    }

    int codepoint = TOKENIZER_BYTE_COUNT;

    for (int previous = 0; previous < byte; ++previous)
    {
        if (!direct_byte(previous))
        {
            ++codepoint;
        }
    }

    return codepoint;
}

static bool vocabulary_bytes(Token *token, const int *inverse_bytes)
{
    size_t length = strlen(token->spelling);
    token->bytes = malloc(length + 1);

    if (token->bytes == NULL)
    {
        return false;
    }

    size_t position = 0;

    while (position < length)
    {
        utf8proc_int32_t codepoint;
        utf8proc_ssize_t used = utf8proc_iterate((const utf8proc_uint8_t *)token->spelling + position,
                                                 (utf8proc_ssize_t)(length - position), &codepoint);
        if (used <= 0)
        {
            return false;
        }

        if (codepoint < 0 || codepoint >= TOKENIZER_BYTE_CODEPOINT_LIMIT || inverse_bytes[codepoint] < 0)
        {
            return false;
        }

        int byte = inverse_bytes[codepoint];
        token->bytes[token->length++] = (unsigned char)byte;
        position += (size_t)used;
    }

    return token->length != 0;
}

static cJSON *read_asset(const char *directory, char *error)
{
    size_t capacity = strlen(directory) + sizeof("\\tokenizer.json");
    char *path = malloc(capacity);

    if (path == NULL)
    {
        fail(error, "Cannot allocate tokenizer.json path.");

        return NULL;
    }

    snprintf(path, capacity, "%s\\tokenizer.json", directory);
    FILE *file = utf8_open_read(path);
    free(path);

    if (file == NULL)
    {
        fail(error, "Cannot open tokenizer.json in the model directory.");

        return NULL;
    }

    char *text = NULL;
    cJSON *asset = NULL;

    if (fseek(file, 0, SEEK_END) != 0)
    {
        goto invalid;
    }

    long length = ftell(file);

    if (length <= 0 || length > TOKENIZER_ASSET_BYTE_LIMIT || fseek(file, 0, SEEK_SET) != 0)
    {
        goto invalid;
    }

    text = malloc((size_t)length + 1);

    if (text == NULL || fread(text, 1, (size_t)length, file) != (size_t)length)
    {
        goto invalid;
    }

    text[length] = '\0';

    if (strlen(text) != (size_t)length || !valid_utf8(text, (size_t)length))
    {
        goto invalid;
    }

    /* cJSON strings cannot represent embedded NUL. Reject that escape in assets,
       while allowing a literal backslash followed by the letters "u0000". */
    for (const char *cursor = text; *cursor; ++cursor)
    {
        if (*cursor == '\\')
        {
            ++cursor;

            if (strncmp(cursor, "u0000", 5) == 0)
            {
                goto invalid;
            }

            if (*cursor == '\0')
            {
                goto invalid;
            }
        }
    }

    asset = cJSON_ParseWithLengthOpts(text, (size_t)length + 1, NULL, true);

    if (!cJSON_IsObject(asset) || !unique_object_keys(asset))
    {
        goto invalid;
    }

    free(text);
    fclose(file);

    return asset;

invalid:
    fail(error, "Malformed or unreadable tokenizer.json.");
    cJSON_Delete(asset);
    free(text);
    fclose(file);

    return NULL;
}

static bool byte_level(const cJSON *object)
{
    return string_is(object, "type", "ByteLevel") && cJSON_IsFalse(field(object, "add_prefix_space")) &&
           cJSON_IsFalse(field(object, "trim_offsets")) && cJSON_IsFalse(field(object, "use_regex"));
}

/* Accept only the pinned NFC/regex/ByteLevel/BPE pipeline, not arbitrary
   tokenizer.json programs that this native implementation cannot interpret. */
static bool supported_pipeline(const cJSON *asset)
{
    const cJSON *pre = field(asset, "pre_tokenizer");
    const cJSON *sequence = field(pre, "pretokenizers");
    const cJSON *split = cJSON_GetArrayItem(sequence, 0);
    const cJSON *model = field(asset, "model");

    return string_is(asset, "version", "1.0") && cJSON_IsNull(field(asset, "truncation")) &&
           cJSON_IsNull(field(asset, "padding")) && string_is(field(asset, "normalizer"), "type", "NFC") &&
           string_is(pre, "type", "Sequence") && cJSON_IsArray(sequence) && cJSON_GetArraySize(sequence) == 2 &&
           string_is(split, "type", "Split") && string_is(field(split, "pattern"), "Regex", PRETOKEN_PATTERN) &&
           string_is(split, "behavior", "Isolated") && cJSON_IsFalse(field(split, "invert")) &&
           byte_level(cJSON_GetArrayItem(sequence, 1)) && byte_level(field(asset, "post_processor")) &&
           byte_level(field(asset, "decoder")) && string_is(model, "type", "BPE") &&
           cJSON_IsNull(field(model, "dropout")) && cJSON_IsNull(field(model, "unk_token")) &&
           string_is(model, "continuing_subword_prefix", "") && string_is(model, "end_of_word_suffix", "") &&
           cJSON_IsFalse(field(model, "fuse_unk")) && cJSON_IsFalse(field(model, "byte_fallback")) &&
           cJSON_IsFalse(field(model, "ignore_merges"));
}

/* Decode the byte-to-Unicode vocabulary alphabet and index spellings for lookup;
   verify that every possible input octet has an initial single-byte token. */
static bool load_vocabulary(Tokenizer *tokenizer)
{
    const cJSON *vocabulary = field(field(tokenizer->asset, "model"), "vocab");
    int count = cJSON_GetArraySize(vocabulary);

    if (!cJSON_IsObject(vocabulary) || count < TOKENIZER_BYTE_COUNT || count > TOKENIZER_ID_LIMIT)
    {
        return false;
    }

    tokenizer->vocabulary_capacity = table_capacity(count);
    tokenizer->vocabulary_slots = calloc(tokenizer->vocabulary_capacity, sizeof(int));
    tokenizer->tokens = calloc(TOKENIZER_ID_LIMIT, sizeof(Token));

    if (tokenizer->vocabulary_slots == NULL || tokenizer->tokens == NULL)
    {
        return false;
    }

    int inverse_bytes[TOKENIZER_BYTE_CODEPOINT_LIMIT];

    for (int codepoint = 0; codepoint < TOKENIZER_BYTE_CODEPOINT_LIMIT; ++codepoint)
    {
        inverse_bytes[codepoint] = -1;
    }

    for (int byte = 0; byte < TOKENIZER_BYTE_COUNT; ++byte)
    {
        inverse_bytes[byte_codepoint(byte)] = byte;
    }

    for (const cJSON *item = vocabulary->child; item != NULL; item = item->next)
    {
        int id;

        if (!integer(item, &id) || id >= count || tokenizer->tokens[id].spelling != NULL || item->string == NULL ||
            vocabulary_lookup(tokenizer, item->string) >= 0)
        {
            return false;
        }

        Token *token = &tokenizer->tokens[id];
        token->spelling = item->string;

        if (!vocabulary_bytes(token, inverse_bytes))
        {
            return false;
        }

        size_t slot = hash_string(token->spelling) & (tokenizer->vocabulary_capacity - 1);

        while (tokenizer->vocabulary_slots[slot] != 0)
        {
            slot = (slot + 1) & (tokenizer->vocabulary_capacity - 1);
        }

        tokenizer->vocabulary_slots[slot] = id + 1;
    }

    /* Every possible input byte needs a base token, even if no merge uses it.
       GPT-2 maps non-printable bytes to code points above 255, not to U+FFFD. */
    for (int byte = 0; byte < TOKENIZER_BYTE_COUNT; ++byte)
    {
        utf8proc_uint8_t spelling[5] = {0};
        utf8proc_encode_char(byte_codepoint(byte), spelling);
        int id = vocabulary_lookup(tokenizer, (const char *)spelling);

        if (id < 0)
        {
            return false;
        }

        tokenizer->byte_ids[byte] = id;
    }

    return true;
}

/* Resolve serialized spelling pairs to ID triples, preserving file order as
   merge priority and rejecting missing or duplicate rules. */
static bool load_merges(Tokenizer *tokenizer)
{
    const cJSON *merges = field(field(tokenizer->asset, "model"), "merges");
    int count = cJSON_GetArraySize(merges);

    if (!cJSON_IsArray(merges) || count > TOKENIZER_MERGE_LIMIT)
    {
        return false;
    }

    tokenizer->merge_capacity = table_capacity(count);
    tokenizer->merge_slots = calloc(tokenizer->merge_capacity, sizeof(int));
    tokenizer->merges = calloc((size_t)count + 1, sizeof(Merge));

    if (tokenizer->merge_slots == NULL || tokenizer->merges == NULL)
    {
        return false;
    }

    int rank = 0;

    for (const cJSON *item = merges->child; item != NULL; item = item->next, ++rank)
    {
        const cJSON *left = cJSON_GetArrayItem(item, 0);
        const cJSON *right = cJSON_GetArrayItem(item, 1);

        if (!cJSON_IsArray(item) || cJSON_GetArraySize(item) != 2 || !cJSON_IsString(left) || !cJSON_IsString(right))
        {
            return false;
        }

        Merge *merge = &tokenizer->merges[rank];
        merge->left = vocabulary_lookup(tokenizer, left->valuestring);
        merge->right = vocabulary_lookup(tokenizer, right->valuestring);

        if (merge->left < 0 || merge->right < 0 || merge_lookup(tokenizer, merge->left, merge->right) >= 0)
        {
            return false;
        }

        size_t capacity = strlen(left->valuestring) + strlen(right->valuestring) + 1;
        char *combined = malloc(capacity);

        if (combined == NULL)
        {
            return false;
        }

        snprintf(combined, capacity, "%s%s", left->valuestring, right->valuestring);
        merge->result = vocabulary_lookup(tokenizer, combined);
        free(combined);

        if (merge->result < 0)
        {
            return false;
        }

        size_t slot = hash_pair(merge->left, merge->right) & (tokenizer->merge_capacity - 1);

        while (tokenizer->merge_slots[slot] != 0)
        {
            slot = (slot + 1) & (tokenizer->merge_capacity - 1);
        }

        tokenizer->merge_slots[slot] = rank + 1;
    }

    return true;
}

/* Install literal added-token matches and their asset-defined special flags.
   Their bytes bypass ordinary-span normalization and BPE merging. */
static bool load_added_tokens(Tokenizer *tokenizer)
{
    const cJSON *added = field(tokenizer->asset, "added_tokens");
    int count = cJSON_GetArraySize(added);

    if (!cJSON_IsArray(added) || count > TOKENIZER_ADDED_TOKEN_LIMIT)
    {
        return false;
    }

    tokenizer->added_ids = calloc((size_t)count + 1, sizeof(int));

    if (tokenizer->added_ids == NULL)
    {
        return false;
    }

    for (const cJSON *item = added->child; item != NULL; item = item->next)
    {
        int id;
        const cJSON *content = field(item, "content");

        if (!integer(field(item, "id"), &id) || !cJSON_IsString(content) || content->valuestring[0] == '\0' ||
            !cJSON_IsFalse(field(item, "single_word")) || !cJSON_IsFalse(field(item, "lstrip")) ||
            !cJSON_IsFalse(field(item, "rstrip")) || !cJSON_IsFalse(field(item, "normalized")) ||
            !cJSON_IsBool(field(item, "special")) || tokenizer->tokens[id].spelling != NULL ||
            !valid_utf8(content->valuestring, strlen(content->valuestring)))
        {
            return false;
        }

        for (int previous = 0; previous < tokenizer->added_count; ++previous)
        {
            if (strcmp(tokenizer->tokens[tokenizer->added_ids[previous]].spelling, content->valuestring) == 0)
            {
                return false;
            }
        }

        Token *token = &tokenizer->tokens[id];
        token->spelling = content->valuestring;
        token->length = strlen(token->spelling);
        token->bytes = malloc(token->length);

        if (token->bytes == NULL)
        {
            return false;
        }

        memcpy(token->bytes, token->spelling, token->length);
        token->added = true;
        token->special = cJSON_IsTrue(field(item, "special"));
        tokenizer->added_ids[tokenizer->added_count++] = id;
    }

    return true;
}

bool tokenizer_open(const char *directory, Tokenizer **result, char *error)
{
    *result = NULL;
    Tokenizer *tokenizer = calloc(1, sizeof(Tokenizer));

    if (tokenizer == NULL)
    {
        return fail(error, "Cannot allocate tokenizer.");
    }

    tokenizer->asset = read_asset(directory, error);

    if (tokenizer->asset == NULL)
    {
        tokenizer_close(tokenizer);

        return false;
    }

    if (!supported_pipeline(tokenizer->asset) || !load_vocabulary(tokenizer) || !load_merges(tokenizer) ||
        !load_added_tokens(tokenizer))
    {
        tokenizer_close(tokenizer);

        return fail(error, "Malformed or incompatible tokenizer.json: pipeline, vocabulary, merges or added tokens.");
    }

    const unsigned char *pattern = (const unsigned char *)PRETOKEN_PATTERN;
    OnigErrorInfo regex_error;
    int status = onig_new(&tokenizer->regex, pattern, pattern + strlen(PRETOKEN_PATTERN), ONIG_OPTION_NONE,
                          ONIG_ENCODING_UTF8, ONIG_SYNTAX_RUBY, &regex_error);
    if (status != ONIG_NORMAL)
    {
        tokenizer_close(tokenizer);

        return fail(error, "Cannot compile tokenizer Unicode regex.");
    }

    *result = tokenizer;

    return true;
}

void tokenizer_close(Tokenizer *tokenizer)
{
    if (tokenizer == NULL)
    {
        return;
    }

    if (tokenizer->regex != NULL)
    {
        onig_free(tokenizer->regex);
    }

    if (tokenizer->tokens != NULL)
    {
        for (int id = 0; id < TOKENIZER_ID_LIMIT; ++id)
        {
            free(tokenizer->tokens[id].bytes);
        }
    }

    free(tokenizer->tokens);
    free(tokenizer->vocabulary_slots);
    free(tokenizer->merges);
    free(tokenizer->merge_slots);
    free(tokenizer->added_ids);
    cJSON_Delete(tokenizer->asset);
    free(tokenizer);
}

/* Growable owned ID output accumulated across ordinary spans and added tokens;
   successful tokenizer_encode transfers its array to the caller. */
typedef struct
{
    int *ids;
    int count;
    int capacity;
} Encoding;

static bool append_id(Encoding *encoding, int id)
{
    if (encoding->count == encoding->capacity)
    {
        int capacity = encoding->capacity == 0 ? TOKENIZER_INITIAL_ENCODING_CAPACITY : encoding->capacity * 2;
        int *ids = realloc(encoding->ids, (size_t)capacity * sizeof(int));

        if (ids == NULL)
        {
            return false;
        }

        encoding->ids = ids;
        encoding->capacity = capacity;
    }

    encoding->ids[encoding->count++] = id;

    return true;
}

/* BPE-merge one pretoken's raw bytes, then append its final IDs to the output.
   Merge candidates cannot cross this piece's boundaries. */
static bool encode_piece(const Tokenizer *tokenizer, const unsigned char *bytes, size_t length, Encoding *encoding)
{
    if (length == 0)
    {
        return true;
    }

    int *pieces = malloc(length * sizeof(int));

    if (pieces == NULL)
    {
        return false;
    }

    for (size_t index = 0; index < length; ++index)
    {
        pieces[index] = tokenizer->byte_ids[bytes[index]];
    }

    /* Merge priority is the position in the merge list, not a vocabulary ID.
       Scan all adjacent pairs, select the lowest rank (leftmost on ties), and
       repeat. The intentionally simple loop keeps BPE's decisions visible. */
    for (;;)
    {
        int best_rank = INT_MAX;
        size_t best_position = 0;

        for (size_t index = 0; index + 1 < length; ++index)
        {
            int rank = merge_lookup(tokenizer, pieces[index], pieces[index + 1]);

            if (rank >= 0 && rank < best_rank)
            {
                best_rank = rank;
                best_position = index;
            }
        }

        if (best_rank == INT_MAX)
        {
            break;
        }

        pieces[best_position] = tokenizer->merges[best_rank].result;
        memmove(pieces + best_position + 1, pieces + best_position + 2, (length - best_position - 2) * sizeof(int));
        --length;
    }

    bool success = true;

    for (size_t index = 0; index < length && success; ++index)
    {
        success = append_id(encoding, pieces[index]);
    }

    free(pieces);

    return success;
}

/* NFC-normalize a span containing no added-token match, isolate regex pretokens,
   and BPE-encode each piece while preserving unmatched bytes as their own spans. */
static bool encode_ordinary(const Tokenizer *tokenizer, const char *text, size_t length, Encoding *encoding)
{
    if (length == 0)
    {
        return true;
    }

    utf8proc_uint8_t *normalized = NULL;
    utf8proc_ssize_t normalized_length = utf8proc_map((const utf8proc_uint8_t *)text, (utf8proc_ssize_t)length,
                                                      &normalized, UTF8PROC_STABLE | UTF8PROC_COMPOSE);
    if (normalized_length < 0)
    {
        return false;
    }

    OnigRegion *region = onig_region_new();

    if (region == NULL)
    {
        free(normalized);

        return false;
    }

    const unsigned char *end = normalized + normalized_length;
    size_t position = 0;
    bool success = true;
    /* Split's "Isolated" behavior preserves both regex matches and unmatched
       spans. BPE may merge within a span, never across pre-token boundaries. */
    while (position < (size_t)normalized_length && success)
    {
        int status =
            onig_search(tokenizer->regex, normalized, end, normalized + position, end, region, ONIG_OPTION_NONE);
        if (status == ONIG_MISMATCH)
        {
            success = encode_piece(tokenizer, normalized + position, (size_t)normalized_length - position, encoding);
            break;
        }

        if (status < 0 || region->end[0] <= region->beg[0])
        {
            success = false;
            break;
        }

        size_t begin = (size_t)region->beg[0];
        size_t finish = (size_t)region->end[0];
        success = encode_piece(tokenizer, normalized + position, begin - position, encoding) &&
                  encode_piece(tokenizer, normalized + begin, finish - begin, encoding);
        position = finish;
    }

    onig_region_free(region, 1);
    free(normalized);

    return success;
}

bool tokenizer_encode(const Tokenizer *tokenizer, const char *text, size_t length, int **ids, int *count, char *error)
{
    *ids = NULL;
    *count = 0;

    if (length > TOKENIZER_TEXT_LIMIT || !valid_utf8(text, length))
    {
        return fail(error, "Invalid text: require valid UTF-8 and at most 1 MiB.");
    }

    Encoding encoding = {0};
    size_t ordinary = 0;
    size_t position = 0;
    bool success = true;
    /* All pinned added tokens are unnormalized, non-word-boundary matches with
       no whitespace stripping. Extract them before NFC, even when adjacent to
       ordinary letters. Earliest match wins; overlapping matches prefer longest. */
    while (position < length && success)
    {
        int match = -1;
        size_t match_length = 0;

        for (int index = 0; index < tokenizer->added_count; ++index)
        {
            int id = tokenizer->added_ids[index];
            const Token *token = &tokenizer->tokens[id];

            if (token->length > match_length && token->length <= length - position &&
                memcmp(text + position, token->spelling, token->length) == 0)
            {
                match = id;
                match_length = token->length;
            }
        }

        if (match >= 0)
        {
            success = encode_ordinary(tokenizer, text + ordinary, position - ordinary, &encoding) &&
                      append_id(&encoding, match);
            position += match_length;
            ordinary = position;
        }
        else
        {
            ++position;
        }
    }

    if (success)
    {
        success = encode_ordinary(tokenizer, text + ordinary, length - ordinary, &encoding);
    }

    if (!success)
    {
        free(encoding.ids);

        return fail(error, "Cannot normalize, pre-tokenize or allocate encoded text.");
    }

    *ids = encoding.ids;
    *count = encoding.count;

    return true;
}

/* Count the malformed/truncated UTF-8 prefix replaced by one U+FFFD, leaving an
   illegal following byte to be handled separately like the reference decoder. */
static size_t invalid_prefix_length(const unsigned char *bytes, size_t length)
{
    unsigned char first = bytes[0];
    int expected = first >= 0xc2 && first <= 0xdf   ? 2
                   : first >= 0xe0 && first <= 0xef ? 3
                   : first >= 0xf0 && first <= 0xf4 ? 4
                                                    : 1;
    size_t prefix = 1;

    while (prefix < (size_t)expected && prefix < length)
    {
        unsigned char next = bytes[prefix];

        if (next < 0x80 || next > 0xbf ||
            (prefix == 1 && ((first == 0xe0 && next < 0xa0) || (first == 0xed && next > 0x9f) ||
                             (first == 0xf0 && next < 0x90) || (first == 0xf4 && next > 0x8f))))
        {
            break;
        }

        ++prefix;
    }

    return prefix;
}

bool tokenizer_token_bytes(const Tokenizer *tokenizer, int id, const unsigned char **bytes, size_t *length)
{
    *bytes = NULL;
    *length = 0;

    if (id < 0 || id >= TOKENIZER_ID_LIMIT || tokenizer->tokens[id].spelling == NULL)
    {
        return false;
    }

    *bytes = tokenizer->tokens[id].bytes;
    *length = tokenizer->tokens[id].length;

    return true;
}

bool tokenizer_decode(const Tokenizer *tokenizer, const int *ids, int count, bool skip_special, char **text,
                      size_t *length, char *error)
{
    *text = NULL;
    *length = 0;
    size_t bytes_length = 0;

    for (int index = 0; index < count; ++index)
    {
        int id = ids[index];

        if (id < 0 || id >= TOKENIZER_ID_LIMIT || tokenizer->tokens[id].spelling == NULL)
        {
            return fail(error, "Invalid token IDs: ID is absent from tokenizer vocabulary.");
        }

        const Token *token = &tokenizer->tokens[id];

        if (!skip_special || !token->special)
        {
            if (token->length > TOKENIZER_TEXT_LIMIT - bytes_length)
            {
                return fail(error, "Decoded token bytes exceed 1 MiB.");
            }

            bytes_length += token->length;
        }
    }

    unsigned char *bytes = malloc(bytes_length + 1);
    char *decoded = malloc(bytes_length * 3 + 1);

    if (bytes == NULL || decoded == NULL)
    {
        free(bytes);
        free(decoded);

        return fail(error, "Cannot allocate decoded text.");
    }

    size_t position = 0;

    for (int index = 0; index < count; ++index)
    {
        const Token *token = &tokenizer->tokens[ids[index]];

        if (!skip_special || !token->special)
        {
            memcpy(bytes + position, token->bytes, token->length);
            position += token->length;
        }
    }

    /* ByteLevel decoding concatenates raw bytes first. A multibyte character
       split over several token IDs must be decoded once, as one UTF-8 sequence. */
    position = 0;
    size_t output = 0;

    while (position < bytes_length)
    {
        utf8proc_int32_t codepoint;
        utf8proc_ssize_t used =
            utf8proc_iterate(bytes + position, (utf8proc_ssize_t)(bytes_length - position), &codepoint);
        if (used > 0)
        {
            memcpy(decoded + output, bytes + position, (size_t)used);
            output += (size_t)used;
            position += (size_t)used;
        }
        else
        {
            /* Rust's from_utf8_lossy (the official ByteLevel decoder) emits one
               replacement for a valid but truncated prefix. An illegal next
               byte is left for the following iteration, not swallowed. */
            memcpy(decoded + output, "\xef\xbf\xbd", 3);
            output += 3;
            position += invalid_prefix_length(bytes + position, bytes_length - position);
        }
    }

    decoded[output] = '\0';
    free(bytes);
    *text = decoded;
    *length = output;

    return true;
}

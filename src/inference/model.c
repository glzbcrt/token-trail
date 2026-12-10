#include "model.h"
#include "etw.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cJSON.h"
#include "windows_utf8.h"

#define MAX_TENSORS (MODEL_GLOBAL_TENSOR_COUNT + MODEL_LAYER_COUNT * BLOCK_WEIGHT_COUNT)

/* One expected weight descriptor. Offsets are relative to the data section;
   required/present distinguish missing weights from an omitted tied-head alias. */
typedef struct
{
    char name[MODEL_TENSOR_NAME_CAPACITY];
    int rank;
    uint64_t shape[2];
    uint64_t begin;
    uint64_t end;
    bool required;
    bool present;
} Tensor;

/* Owns the weight-file stream and validated descriptors. Expanded host tensors
   are returned separately, so opening metadata does not retain an FP32 model. */
struct Model
{
    ModelInfo info;
    FILE *weights;
    char *weights_path;
    char *weights_native_path;
    uint64_t data_start;
    Tensor tensors[MAX_TENSORS];
};

static bool unique_keys(const cJSON *object)
{
    for (const cJSON *item = object->child; item != NULL; item = item->next)
    {
        for (const cJSON *other = item->next; other != NULL; other = other->next)
        {
            if (strcmp(item->string, other->string) == 0)
            {
                return false;
            }
        }
    }

    return true;
}

static bool contains_null_escape(const char *text)
{
    /* cJSON exposes C strings, so an embedded JSON NUL would hide a suffix. */
    bool in_string = false;

    for (const char *cursor = text; *cursor != '\0'; ++cursor)
    {
        if (*cursor == '"')
        {
            in_string = !in_string;
        }
        else if (in_string && *cursor == '\\')
        {
            ++cursor;

            if (*cursor == '\0')
            {
                break;
            }

            if (strncmp(cursor, "u0000", 5) == 0)
            {
                return true;
            }
        }
    }

    return false;
}

static char *model_path(const char *directory, const char *filename)
{
    size_t capacity = strlen(directory) + strlen(filename) + 2;
    char *path = malloc(capacity);

    if (path != NULL)
    {
        snprintf(path, capacity, "%s\\%s", directory, filename);
    }

    return path;
}

/* Read bounded config JSON without accepting duplicate keys or hidden NUL suffixes. */
static cJSON *read_configuration(const char *directory, char *error)
{
    char *path = model_path(directory, "config.json");

    if (path == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate config.json path.");

        return NULL;
    }

    FILE *file = utf8_open_read(path);
    free(path);

    if (file == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot open config.json in the model directory.");

        return NULL;
    }

    char *text = NULL;
    cJSON *configuration = NULL;

    if (fseek(file, 0, SEEK_END) != 0)
    {
        goto invalid;
    }

    long length = ftell(file);

    if (length <= 0 || length > MODEL_CONFIG_BYTE_LIMIT || fseek(file, 0, SEEK_SET) != 0)
    {
        goto invalid;
    }

    text = malloc((size_t)length + 1);

    if (text == NULL || fread(text, 1, (size_t)length, file) != (size_t)length)
    {
        goto invalid;
    }

    text[length] = '\0';

    if (strlen(text) != (size_t)length || contains_null_escape(text))
    {
        goto invalid;
    }

    configuration = cJSON_ParseWithLengthOpts(text, (size_t)length + 1, NULL, true);

    if (!cJSON_IsObject(configuration) || !unique_keys(configuration))
    {
        goto invalid;
    }

    free(text);
    fclose(file);

    return configuration;

invalid:
    snprintf(error, MODEL_ERROR_CAPACITY, "Malformed or unreadable config.json.");
    cJSON_Delete(configuration);
    free(text);
    fclose(file);

    return NULL;
}

/* Reject architectures/settings this fixed native implementation cannot execute. */
static bool configuration_matches(const cJSON *configuration, char *error)
{
    const struct
    {
        const char *name;
        double value;
    } numbers[] = {{"hidden_size", MODEL_HIDDEN_SIZE},
                   {"intermediate_size", MODEL_INTERMEDIATE_SIZE},
                   {"num_hidden_layers", MODEL_LAYER_COUNT},
                   {"num_attention_heads", MODEL_QUERY_HEAD_COUNT},
                   {"num_key_value_heads", MODEL_KV_HEAD_COUNT},
                   {"head_dim", MODEL_HEAD_DIMENSION},
                   {"vocab_size", MODEL_VOCABULARY_SIZE},
                   {"max_position_embeddings", MODEL_POSITION_LIMIT},
                   {"rope_theta", MODEL_ROPE_THETA},
                   {"rms_norm_eps", MODEL_RMS_NORM_EPSILON},
                   {"attention_dropout", MODEL_ATTENTION_DROPOUT},
                   {"eos_token_id", MODEL_IM_END_TOKEN_ID}};

    const struct
    {
        const char *name;
        const char *value;
    } strings[] = {{"model_type", "qwen3"}, {"hidden_act", "silu"}, {"torch_dtype", "bfloat16"}};

    for (size_t index = 0; index < sizeof(strings) / sizeof(strings[0]); ++index)
    {
        const cJSON *item = cJSON_GetObjectItemCaseSensitive(configuration, strings[index].name);

        if (!cJSON_IsString(item) || strcmp(item->valuestring, strings[index].value) != 0)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "incompatible config.json: %s.", strings[index].name);

            return false;
        }
    }

    for (size_t index = 0; index < sizeof(numbers) / sizeof(numbers[0]); ++index)
    {
        const cJSON *item = cJSON_GetObjectItemCaseSensitive(configuration, numbers[index].name);

        if (!cJSON_IsNumber(item) || !isfinite(item->valuedouble) || item->valuedouble != numbers[index].value)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "incompatible config.json: %s.", numbers[index].name);

            return false;
        }
    }

    const cJSON *architecture = cJSON_GetObjectItemCaseSensitive(configuration, "architectures");
    const cJSON *name = cJSON_GetArrayItem(architecture, 0);

    if (!cJSON_IsArray(architecture) || cJSON_GetArraySize(architecture) != 1 || !cJSON_IsString(name) ||
        strcmp(name->valuestring, "Qwen3ForCausalLM") != 0 ||
        !cJSON_IsTrue(cJSON_GetObjectItemCaseSensitive(configuration, "tie_word_embeddings")) ||
        !cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(configuration, "attention_bias")) ||
        !cJSON_IsFalse(cJSON_GetObjectItemCaseSensitive(configuration, "use_sliding_window")) ||
        !cJSON_IsNull(cJSON_GetObjectItemCaseSensitive(configuration, "rope_scaling")) ||
        !cJSON_IsNull(cJSON_GetObjectItemCaseSensitive(configuration, "sliding_window")))
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "incompatible config.json: architecture or attention settings.");

        return false;
    }

    return true;
}

/* Build the pinned tensor schema; layer entries follow BlockWeight order so
   later loading and GPU upload share the same index-to-operation mapping. */
static void expected_tensors(Model *model)
{
    const struct
    {
        const char *suffix;
        int rank;
        uint64_t first;
        uint64_t second;
    } layer_tensors[] = {{"input_layernorm.weight", 1, MODEL_HIDDEN_SIZE, 0},
                         {"post_attention_layernorm.weight", 1, MODEL_HIDDEN_SIZE, 0},
                         {"self_attn.q_proj.weight", 2, MODEL_QUERY_WIDTH, MODEL_HIDDEN_SIZE},
                         {"self_attn.k_proj.weight", 2, MODEL_KV_WIDTH, MODEL_HIDDEN_SIZE},
                         {"self_attn.v_proj.weight", 2, MODEL_KV_WIDTH, MODEL_HIDDEN_SIZE},
                         {"self_attn.o_proj.weight", 2, MODEL_HIDDEN_SIZE, MODEL_QUERY_WIDTH},
                         {"self_attn.q_norm.weight", 1, MODEL_HEAD_DIMENSION, 0},
                         {"self_attn.k_norm.weight", 1, MODEL_HEAD_DIMENSION, 0},
                         {"mlp.gate_proj.weight", 2, MODEL_INTERMEDIATE_SIZE, MODEL_HIDDEN_SIZE},
                         {"mlp.up_proj.weight", 2, MODEL_INTERMEDIATE_SIZE, MODEL_HIDDEN_SIZE},
                         {"mlp.down_proj.weight", 2, MODEL_HIDDEN_SIZE, MODEL_INTERMEDIATE_SIZE}};

    Tensor *embedding = &model->tensors[0];
    strcpy(embedding->name, "model.embed_tokens.weight");
    embedding->rank = 2;
    embedding->shape[0] = MODEL_VOCABULARY_SIZE;
    embedding->shape[1] = MODEL_HIDDEN_SIZE;
    embedding->required = true;

    model->tensors[1] = *embedding;
    strcpy(model->tensors[1].name, "lm_head.weight");
    /* A tied output alias may be omitted by a safetensors serializer. */
    model->tensors[1].required = false;

    Tensor *normalization = &model->tensors[2];
    strcpy(normalization->name, "model.norm.weight");
    normalization->rank = 1;
    normalization->shape[0] = MODEL_HIDDEN_SIZE;
    normalization->required = true;

    size_t position = MODEL_GLOBAL_TENSOR_COUNT;

    for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
    {
        for (size_t index = 0; index < sizeof(layer_tensors) / sizeof(layer_tensors[0]); ++index)
        {
            Tensor *tensor = &model->tensors[position++];
            snprintf(tensor->name, sizeof(tensor->name), "model.layers.%d.%s", layer, layer_tensors[index].suffix);
            tensor->rank = layer_tensors[index].rank;
            tensor->shape[0] = layer_tensors[index].first;
            tensor->shape[1] = layer_tensors[index].second;
            tensor->required = true;
        }
    }
}

static bool unsigned_integer(const cJSON *value, uint64_t *result)
{
    /* JSON numbers are doubles here: reject values beyond exact integer range. */
    if (!cJSON_IsNumber(value) || !isfinite(value->valuedouble) || value->valuedouble < 0 ||
        value->valuedouble > JSON_MAX_SAFE_INTEGER || floor(value->valuedouble) != value->valuedouble)
    {
        return false;
    }

    *result = (uint64_t)value->valuedouble;

    return true;
}

/* Validate a descriptor's dtype, exact shape, and BF16 byte interval.
   This inspects JSON only; payload bytes are read later by expand_tensor. */
static bool read_tensor(Tensor *tensor, const cJSON *description, uint64_t data_size)
{
    if (!cJSON_IsObject(description) || !unique_keys(description) || cJSON_GetArraySize(description) != 3)
    {
        return false;
    }

    const cJSON *dtype = cJSON_GetObjectItemCaseSensitive(description, "dtype");
    const cJSON *shape = cJSON_GetObjectItemCaseSensitive(description, "shape");
    const cJSON *offsets = cJSON_GetObjectItemCaseSensitive(description, "data_offsets");

    if (!cJSON_IsString(dtype) || strcmp(dtype->valuestring, "BF16") != 0 || !cJSON_IsArray(shape) ||
        cJSON_GetArraySize(shape) != tensor->rank || !cJSON_IsArray(offsets) || cJSON_GetArraySize(offsets) != 2)
    {
        return false;
    }

    uint64_t elements = 1;

    for (int dimension = 0; dimension < tensor->rank; ++dimension)
    {
        uint64_t actual = 0;

        if (!unsigned_integer(cJSON_GetArrayItem(shape, dimension), &actual) || actual != tensor->shape[dimension])
        {
            return false;
        }

        elements *= actual;
    }

    if (!unsigned_integer(cJSON_GetArrayItem(offsets, 0), &tensor->begin) ||
        !unsigned_integer(cJSON_GetArrayItem(offsets, 1), &tensor->end) || tensor->end < tensor->begin ||
        tensor->end > data_size || tensor->end - tensor->begin != elements * BF16_ELEMENT_BYTES)
    {
        return false;
    }

    tensor->present = true;

    return true;
}

static int compare_tensor_offsets(const void *left, const void *right)
{
    const Tensor *first = *(const Tensor *const *)left;
    const Tensor *second = *(const Tensor *const *)right;

    return (first->begin > second->begin) - (first->begin < second->begin);
}

/* Match every serialized tensor to the schema, require all mandatory weights,
   and prove that data intervals cover the payload without overlaps or holes. */
static bool validate_header(Model *model, const cJSON *header, uint64_t data_size, char *error)
{
    if (!cJSON_IsObject(header) || !unique_keys(header))
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Malformed or duplicate safetensors header keys.");

        return false;
    }

    Tensor *ranges[MAX_TENSORS];
    size_t count = 0;

    for (const cJSON *item = header->child; item != NULL; item = item->next)
    {
        if (strcmp(item->string, "__metadata__") == 0)
        {
            if (!cJSON_IsObject(item) || !unique_keys(item))
            {
                snprintf(error, MODEL_ERROR_CAPACITY, "Invalid safetensors metadata.");

                return false;
            }

            for (const cJSON *entry = item->child; entry != NULL; entry = entry->next)
            {
                if (!cJSON_IsString(entry))
                {
                    snprintf(error, MODEL_ERROR_CAPACITY, "Safetensors metadata values must be strings.");

                    return false;
                }
            }

            continue;
        }

        Tensor *tensor = NULL;

        for (size_t index = 0; index < MAX_TENSORS; ++index)
        {
            if (strcmp(item->string, model->tensors[index].name) == 0)
            {
                tensor = &model->tensors[index];
                break;
            }
        }

        if (tensor == NULL || !read_tensor(tensor, item, data_size))
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Invalid safetensors tensor: %.120s (dtype, shape, or data range).",
                     item->string);
            return false;
        }

        ranges[count++] = tensor;
    }

    for (size_t index = 0; index < MAX_TENSORS; ++index)
    {
        const Tensor *tensor = &model->tensors[index];

        if (tensor->required && !tensor->present)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Missing required safetensors tensor: %s.", tensor->name);

            return false;
        }
    }

    /* Offsets are relative to the data section, not the start of the file. */
    qsort(ranges, count, sizeof(ranges[0]), compare_tensor_offsets);
    uint64_t cursor = 0;

    for (size_t index = 0; index < count; ++index)
    {
        if (ranges[index]->begin != cursor)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Safetensors data ranges overlap or contain gaps.");

            return false;
        }

        cursor = ranges[index]->end;
    }

    if (cursor != data_size)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Safetensors payload has trailing or missing data.");

        return false;
    }

    model->info.tensor_count = (int)count;

    return true;
}

/* Keep the safetensors stream open after decoding its length prefix and header.
   Record the data-section origin for subsequent selected-tensor reads. */
static bool open_weights(const char *directory, Model *model, char *error)
{
    char *path = model_path(directory, "model.safetensors");

    if (path == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate model.safetensors path.");

        return false;
    }

    model->weights = utf8_open_read(path);

    if (model->weights != NULL)
    {
        model->weights_path = utf8_full_path(path);
        model->weights_native_path = utf8_native_file_path(model->weights);
    }

    free(path);

    if (model->weights == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot open model.safetensors in the model directory.");

        return false;
    }

    unsigned char length_bytes[SAFETENSORS_LENGTH_BYTES];

    if (_fseeki64(model->weights, 0, SEEK_END) != 0)
    {
        goto invalid;
    }

    int64_t file_size = _ftelli64(model->weights);

    if (file_size < SAFETENSORS_LENGTH_BYTES || _fseeki64(model->weights, 0, SEEK_SET) != 0 ||
        fread(length_bytes, 1, sizeof(length_bytes), model->weights) != sizeof(length_bytes))
    {
        goto invalid;
    }

    uint64_t header_size = 0;

    for (unsigned int byte = 0; byte < SAFETENSORS_LENGTH_BYTES; ++byte)
    {
        header_size |= (uint64_t)length_bytes[byte] << (8 * byte);
    }

    if (header_size < 2 || header_size > SAFETENSORS_HEADER_BYTE_LIMIT ||
        header_size % SAFETENSORS_HEADER_ALIGNMENT != 0 || header_size > (uint64_t)file_size - SAFETENSORS_LENGTH_BYTES)
    {
        goto invalid;
    }

    char *text = malloc((size_t)header_size + 1);

    if (text == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate safetensors header.");

        return false;
    }

    if (fread(text, 1, (size_t)header_size, model->weights) != (size_t)header_size)
    {
        free(text);
        goto invalid;
    }

    text[header_size] = '\0';

    if (text[0] != '{' || strlen(text) != header_size || contains_null_escape(text))
    {
        free(text);
        goto invalid;
    }

    cJSON *header = cJSON_ParseWithLengthOpts(text, (size_t)header_size + 1, NULL, true);
    free(text);
    model->data_start = SAFETENSORS_LENGTH_BYTES + header_size;
    bool valid = validate_header(model, header, (uint64_t)file_size - model->data_start, error);
    cJSON_Delete(header);

    return valid;

invalid:
    snprintf(error, MODEL_ERROR_CAPACITY, "Malformed or truncated model.safetensors header.");

    return false;
}

bool model_open(const char *directory, Model **model, char *error)
{
    *model = NULL;
    cJSON *configuration = read_configuration(directory, error);

    if (configuration == NULL)
    {
        return false;
    }

    bool compatible = configuration_matches(configuration, error);
    cJSON_Delete(configuration);

    if (!compatible)
    {
        return false;
    }

    Model *opened = calloc(1, sizeof(*opened));

    if (opened == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate model metadata.");

        return false;
    }

    opened->info.vocabulary_size = MODEL_VOCABULARY_SIZE;
    opened->info.hidden_size = MODEL_HIDDEN_SIZE;
    expected_tensors(opened);

    if (!open_weights(directory, opened, error))
    {
        model_close(opened);

        return false;
    }

    *model = opened;

    return true;
}

const ModelInfo *model_info(const Model *model)
{
    return &model->info;
}

const char *model_weights_path(const Model *model)
{
    return model->weights_path;
}

const char *model_weights_native_path(const Model *model)
{
    return model->weights_native_path;
}

/* Keep native BF16 bits or expand them exactly to FP32, rejecting non-finite
   weights in either mode. Only one host tensor is materialized at a time. */
static bool expand_tensor(Model *model, const Tensor *tensor, const char *description, bool bf16, void **weights,
                          char *error)
{
    _Static_assert(sizeof(float) == 4, "BF16 expansion requires a 32-bit float.");
    size_t elements = (size_t)tensor->shape[0];

    if (tensor->rank == 2)
    {
        elements *= (size_t)tensor->shape[1];
    }

    *weights = NULL;
    engine_etw_tensor_read_begin(tensor->name, tensor->rank, tensor->shape, elements);
    size_t scalar_bytes = bf16 ? BF16_ELEMENT_BYTES : sizeof(float);
    void *converted = malloc(elements * scalar_bytes);

    if (converted == NULL)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot allocate %s %s.", bf16 ? "BF16" : "FP32", description);
        engine_etw_tensor_read_end(tensor->name, false, error);

        return false;
    }

    if (_fseeki64(model->weights, (int64_t)(model->data_start + tensor->begin), SEEK_SET) != 0)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Cannot seek to %s.", description);
        engine_etw_tensor_read_end(tensor->name, false, error);
        free(converted);

        return false;
    }

    unsigned char serialized[MODEL_WEIGHT_READ_BYTES];
    size_t position = 0;

    while (position < elements)
    {
        size_t count = elements - position;

        if (count > sizeof(serialized) / BF16_ELEMENT_BYTES)
        {
            count = sizeof(serialized) / BF16_ELEMENT_BYTES;
        }

        if (fread(serialized, BF16_ELEMENT_BYTES, count, model->weights) != count)
        {
            snprintf(error, MODEL_ERROR_CAPACITY, "Truncated or unreadable %s.", description);
            engine_etw_tensor_read_end(tensor->name, false, error);
            free(converted);

            return false;
        }

        for (size_t index = 0; index < count; ++index)
        {
            /*
             * BF16 stores the upper 16 bits of an IEEE-754 FP32 value.
             * Appending sixteen zero bits expands it exactly, without rounding.
             */
            uint32_t bits = ((uint32_t)serialized[BF16_ELEMENT_BYTES * index] |
                             ((uint32_t)serialized[BF16_ELEMENT_BYTES * index + 1] << 8))
                            << BF16_TO_FP32_SHIFT;
            float value;
            memcpy(&value, &bits, sizeof(bits));

            if (!isfinite(value))
            {
                snprintf(error, MODEL_ERROR_CAPACITY, "Non-finite %s.", description);
                engine_etw_tensor_read_end(tensor->name, false, error);
                free(converted);

                return false;
            }

            if (bf16)
            {
                ((uint16_t *)converted)[position + index] = (uint16_t)(bits >> BF16_TO_FP32_SHIFT);
            }
            else
            {
                ((float *)converted)[position + index] = value;
            }
        }

        position += count;
    }

    *weights = converted;
    engine_etw_tensor_read_end(tensor->name, true, NULL);

    return true;
}

bool model_load_embedding_weights(Model *model, bool bf16, void **weights, char *error)
{
    return expand_tensor(model, &model->tensors[0], "embedding weight", bf16, weights, error);
}

bool model_load_block_weights(Model *model, BlockWeights *weights, char *error)
{
    return model_load_layer_weights(model, 0, false, weights, error);
}

bool model_load_layer_weights(Model *model, int layer, bool bf16, BlockWeights *weights, char *error)
{
    memset(weights, 0, sizeof(*weights));

    if (layer < 0 || layer >= MODEL_LAYER_COUNT)
    {
        snprintf(error, MODEL_ERROR_CAPACITY, "Invalid decoder layer index.");

        return false;
    }

    /* expected_tensors stores each layer in BlockWeight order. Callers can
       upload and release one host layer at a time instead of retaining all. */
    for (int index = 0; index < BLOCK_WEIGHT_COUNT; ++index)
    {
        const Tensor *tensor = &model->tensors[MODEL_GLOBAL_TENSOR_COUNT + layer * BLOCK_WEIGHT_COUNT + index];
        weights->names[index] = tensor->name;
        weights->shapes[index] = tensor->shape;
        weights->elements[index] = (size_t)tensor->shape[0];

        if (tensor->rank == 2)
        {
            weights->elements[index] *= (size_t)tensor->shape[1];
        }

        if (!expand_tensor(model, tensor, tensor->name, bf16, &weights->values[index], error))
        {
            model_free_block_weights(weights);

            return false;
        }
    }

    return true;
}

bool model_load_final_norm(Model *model, bool bf16, void **weights, char *error)
{
    return expand_tensor(model, &model->tensors[2], "model.norm.weight", bf16, weights, error);
}

void model_free_block_weights(BlockWeights *weights)
{
    for (int index = 0; index < BLOCK_WEIGHT_COUNT; ++index)
    {
        free(weights->values[index]);
    }

    memset(weights, 0, sizeof(*weights));
}

void model_close(Model *model)
{
    if (model != NULL)
    {
        if (model->weights != NULL)
        {
            fclose(model->weights);
        }

        free(model->weights_path);
        free(model->weights_native_path);
    }

    free(model);
}

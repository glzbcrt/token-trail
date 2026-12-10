#include "block.h"
#include "embedding.h"

#include <stdlib.h>
#include <string.h>

static const struct
{
    const char *name;
    int width;
} stages[BLOCK_STAGE_COUNT] = {
    {"embeddings", MODEL_HIDDEN_SIZE},
    {"input_normalized", MODEL_HIDDEN_SIZE},
    {"query_projected", MODEL_QUERY_WIDTH},
    {"key_projected", MODEL_KV_WIDTH},
    {"value", MODEL_KV_WIDTH},
    {"query_normalized", MODEL_QUERY_WIDTH},
    {"key_normalized", MODEL_KV_WIDTH},
    {"query_rotated", MODEL_QUERY_WIDTH},
    {"key_rotated", MODEL_KV_WIDTH},
    {"attention_context", MODEL_QUERY_WIDTH},
    {"attention_output", MODEL_HIDDEN_SIZE},
    {"attention_residual", MODEL_HIDDEN_SIZE},
    {"mlp_normalized", MODEL_HIDDEN_SIZE},
    {"gate_projected", MODEL_INTERMEDIATE_SIZE},
    {"up_projected", MODEL_INTERMEDIATE_SIZE},
    {"gated_mlp", MODEL_INTERMEDIATE_SIZE},
    {"mlp_output", MODEL_HIDDEN_SIZE},
    {"block_output", MODEL_HIDDEN_SIZE},
};

const char *block_stage_name(BlockStage stage)
{
    return stages[stage].name;
}

int block_stage_width(BlockStage stage)
{
    return stages[stage].width;
}

bool block_run(Model *model, const BlockRequest *request, BlockResult *result, char *error)
{
    memset(result, 0, sizeof(*result));
    void *embedding_weights = NULL;
    float *embeddings = NULL;
    BlockWeights block_weights = {0};
    bool success = model_load_block_weights(model, &block_weights, error);

    if (success)
    {
        success = model_load_embedding_weights(model, false, &embedding_weights, error);
    }

    if (success)
    {
        success = gpu_embeddings(embedding_weights, MODEL_VOCABULARY_SIZE, MODEL_HIDDEN_SIZE, request->token_ids,
                                 request->count, &embeddings, error);
    }

    free(embedding_weights);

    if (success)
    {
        success = gpu_decoder_block(embeddings, &block_weights, request, result, error);
    }

    free(embeddings);
    model_free_block_weights(&block_weights);

    return success;
}

void block_result_free(BlockResult *result)
{
    for (int stage = 0; stage < BLOCK_STAGE_COUNT; ++stage)
    {
        free(result->values[stage]);
    }

    memset(result, 0, sizeof(*result));
}

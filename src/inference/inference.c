#include "inference.h"

#include <stdlib.h>
#include <string.h>

void logits_result_free(LogitsResult *result)
{
    free(result->logits);
    free(result->embeddings);

    for (int layer = 0; layer < MODEL_LAYER_COUNT; ++layer)
    {
        free(result->layer_outputs[layer]);
    }

    free(result->final_normalized);
    memset(result, 0, sizeof(*result));
}

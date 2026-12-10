#ifndef TOKEN_TRAIL_DECISIONS_H
#define TOKEN_TRAIL_DECISIONS_H

#include "inference.h"
#include "tokenizer.h"
#include "cJSON.h"

#define DECISION_QUESTION_LIMIT 16
#define DECISION_OPTION_LIMIT 26
#define DECISION_WARNING "Experimental constrained LM scoring; not a trained decision head or calibrated confidence."

typedef enum
{
    DECISION_PREDICATE,
    DECISION_CHOICE,
    DECISION_SCORE
} DecisionType;

typedef struct
{
    const char *text;
    size_t length;
} DecisionString;

typedef struct
{
    DecisionString value, description;
    int token_id;
} DecisionOption;

typedef struct
{
    DecisionType type;
    DecisionString name, instructions;
    DecisionOption options[DECISION_OPTION_LIMIT];
    int option_count;
    char *prompt, *definition;
    int *token_ids;
    int token_count;
} DecisionQuestion;

typedef struct
{
    cJSON *source;
    DecisionString input;
    DecisionQuestion *questions;
    int count;
    float *logits;
} DecisionRequest;

typedef struct
{
    double logits[DECISION_OPTION_LIMIT], probabilities[DECISION_OPTION_LIMIT];
    double raw_probabilities[DECISION_OPTION_LIMIT];
    double value, allowed_mass, entropy;
    int selected;
} DecisionAnswer;

typedef struct
{
    DecisionAnswer answers[DECISION_QUESTION_LIMIT];
    int completed, input_tokens, cached_tokens;
    bool cancelled;
} DecisionResult;

const char *decision_type_name(DecisionType type);
/* Validate the whole text-only request and tokenize every rendered question
   before touching the exclusively owned decoder. Strings preserve embedded NUL. */
bool decision_request_parse(const Tokenizer *tokenizer, int context_size, const char *json, size_t length,
                            DecisionRequest *request, char *error);
void decision_request_free(DecisionRequest *request);
bool decision_run(GpuDecoder *decoder, const Tokenizer *tokenizer, const DecisionRequest *request,
                  bool (*cancelled)(void *), void *context, DecisionResult *result, char *error);
cJSON *decision_result_json(const DecisionRequest *request, const DecisionResult *result);

#endif

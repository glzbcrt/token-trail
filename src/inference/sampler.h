#ifndef INFERENCE_SAMPLER_H
#define INFERENCE_SAMPLER_H

#include <stdbool.h>
#include <stdint.h>

#include "constants.h"

/* Host-side selection policy: temperature zero is greedy; top_k zero disables
   that filter. Positive-temperature sampling applies top-k before top-p. */
typedef struct {
    double temperature;
    int top_k;
    double top_p;
} SamplingSettings;

/* Request-local policy and evolving PRNG state; no global random sequence. */
typedef struct Sampler Sampler;

/* Optional observations of the actual selection, not a second sampling pass.
   Candidate probabilities follow raw-logit rank with lowest-ID tie breaks.
   Forced tokens bypass the sampler and have no corresponding diagnostics. */
typedef struct {
    uint64_t state_before;
    uint64_t state_after;
    bool random_draw;
    double uniform;
    int top_k_count;
    int top_p_count;
    double retained_mass;
    double entropy;
    double selected_probability;
    double candidate_probabilities[GENERATION_LOGITS_TOP_COUNT];
} SamplerDiagnostics;

/* Choose the pinned thinking/non-thinking defaults before request overrides. */
SamplingSettings sampling_defaults(bool enable_thinking);

/* Each sampler owns its settings and random state. NULL seed requests a Windows
   OS-generated seed; sampler_seed returns the effective seed for replay. */
bool sampler_open(const SamplingSettings *settings, const uint32_t *seed,
                  Sampler **sampler, char *error);
uint32_t sampler_seed(const Sampler *sampler);
void sampler_close(Sampler *sampler);

/* Select an ID from finite FP32 scores, with lowest-ID tie breaks. IDs index the
   supplied vector. Random draws advance only this sampler's state.
   Optional probabilities has count entries and receives the final filtered,
   normalized distribution; selection does not run the model or update KV.
   Optional diagnostics observes the same draw without advancing it again. */
bool sampler_select(Sampler *sampler, const float *logits, int count,
                    int *token_id, double *probabilities,
                    SamplerDiagnostics *diagnostics, char *error);

#endif

#include "sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>

/* Owns one request's effective settings, replayable seed, and advancing state.
   The seed is fixed for reporting; random_state changes on probabilistic draws. */
struct Sampler
{
    SamplingSettings settings;
    uint32_t seed;
    uint64_t random_state;
};

/* Sortable vocabulary entry: retain its original ID while ranking by score.
   weight evolves from unnormalized exponential mass to final probability. */
typedef struct
{
    int token_id;
    float logit;
    double weight;
} SamplingCandidate;

static int compare_candidates(const void *left, const void *right)
{
    const SamplingCandidate *a = left;
    const SamplingCandidate *b = right;

    if (a->logit != b->logit)
    {
        return a->logit > b->logit ? -1 : 1;
    }

    return a->token_id < b->token_id ? -1 : (a->token_id != b->token_id);
}

static double random_unit_interval(Sampler *sampler)
{
    /* SplitMix64: request-owned state, unsigned wraparound, then 53 random bits
       mapped to [0,1). This is reproducible sampling, not cryptographic output. */
    sampler->random_state += SPLITMIX64_INCREMENT;
    uint64_t mixed = sampler->random_state;
    mixed = (mixed ^ (mixed >> SPLITMIX64_SHIFT_1)) * SPLITMIX64_MULTIPLIER_1;
    mixed = (mixed ^ (mixed >> SPLITMIX64_SHIFT_2)) * SPLITMIX64_MULTIPLIER_2;
    mixed ^= mixed >> SPLITMIX64_SHIFT_3;

    return (double)(mixed >> SAMPLER_RANDOM_DISCARD_BITS) / SAMPLER_RANDOM_SCALE;
}

SamplingSettings sampling_defaults(bool enable_thinking)
{
    SamplingSettings settings = {enable_thinking ? SAMPLING_THINKING_TEMPERATURE : SAMPLING_NON_THINKING_TEMPERATURE,
                                 SAMPLING_DEFAULT_TOP_K,
                                 enable_thinking ? SAMPLING_THINKING_TOP_P : SAMPLING_NON_THINKING_TOP_P};
    return settings;
}

bool sampler_open(const SamplingSettings *settings, const uint32_t *seed, Sampler **sampler, char *error)
{
    *sampler = NULL;

    if (!isfinite(settings->temperature) || settings->temperature < 0 || settings->top_k < 0 ||
        !isfinite(settings->top_p) || settings->top_p <= 0 || settings->top_p > 1)
    {
        snprintf(error, SAMPLER_ERROR_CAPACITY,
                 "Invalid sampling settings: require finite "
                 "temperature >= 0, integer top_k >= 0, and top_p in (0, 1].");
        return false;
    }

    Sampler *opened = calloc(1, sizeof(Sampler));

    if (opened == NULL)
    {
        snprintf(error, SAMPLER_ERROR_CAPACITY, "Cannot allocate sampler.");

        return false;
    }

    opened->settings = *settings;

    if (seed != NULL)
    {
        opened->seed = *seed;
    }
    else if (BCryptGenRandom(NULL, (PUCHAR)&opened->seed, sizeof(opened->seed), BCRYPT_USE_SYSTEM_PREFERRED_RNG) < 0)
    {
        free(opened);
        snprintf(error, SAMPLER_ERROR_CAPACITY, "Cannot obtain an OS sampling seed.");

        return false;
    }

    opened->random_state = opened->seed;
    *sampler = opened;

    return true;
}

uint32_t sampler_seed(const Sampler *sampler)
{
    return sampler->seed;
}

void sampler_close(Sampler *sampler)
{
    free(sampler);
}

bool sampler_select(Sampler *sampler, const float *logits, int count, int *token_id, double *probabilities,
                    SamplerDiagnostics *diagnostics, char *error)
{
    if (diagnostics != NULL)
    {
        memset(diagnostics, 0, sizeof(*diagnostics));
        diagnostics->state_before = sampler->random_state;
        diagnostics->state_after = sampler->random_state;
    }

    if (count < 1)
    {
        snprintf(error, SAMPLER_ERROR_CAPACITY, "Invalid sampling logits: require a nonempty vector.");

        return false;
    }

    int best = 0;

    for (int token = 0; token < count; ++token)
    {
        if (!isfinite(logits[token]))
        {
            snprintf(error, SAMPLER_ERROR_CAPACITY, "Invalid sampling logits: every value must be finite FP32.");

            return false;
        }

        if (logits[token] > logits[best])
        {
            best = token;
        }
    }

    if (sampler->settings.temperature == 0)
    {
        if (probabilities != NULL)
        {
            memset(probabilities, 0, (size_t)count * sizeof(double));
            probabilities[best] = 1;
        }

        *token_id = best;

        if (diagnostics != NULL)
        {
            diagnostics->top_k_count = 1;
            diagnostics->top_p_count = 1;
            diagnostics->retained_mass = 1;
            diagnostics->selected_probability = 1;
            diagnostics->candidate_probabilities[0] = 1;
        }

        return true;
    }

    SamplingCandidate *candidates = malloc((size_t)count * sizeof(SamplingCandidate));

    if (candidates == NULL)
    {
        snprintf(error, SAMPLER_ERROR_CAPACITY, "Cannot allocate sampling candidates.");

        return false;
    }

    for (int token = 0; token < count; ++token)
    {
        candidates[token].token_id = token;
        candidates[token].logit = logits[token];
    }

    qsort(candidates, (size_t)count, sizeof(SamplingCandidate), compare_candidates);
    int kept = sampler->settings.top_k > 0 && sampler->settings.top_k < count ? sampler->settings.top_k : count;
    double total = 0;

    for (int rank = 0; rank < kept; ++rank)
    {
        /* Subtract before dividing, in FP64: even tiny positive temperatures
           keep a maximal logit's weight exactly 1 instead of overflowing. */
        double difference = (double)candidates[rank].logit - (double)logits[best];
        candidates[rank].weight = exp(difference / sampler->settings.temperature);
        total += candidates[rank].weight;
    }

    if (!isfinite(total) || total <= 0)
    {
        free(candidates);
        snprintf(error, SAMPLER_ERROR_CAPACITY, "Unusable sampling distribution: no finite positive mass.");

        return false;
    }

    int top_k_count = kept;
    double top_k_total = total;

    if (sampler->settings.top_p < 1)
    {
        /* Nucleus mass is measured AFTER top-k normalization. Include the
           threshold-reaching token, retaining at least one candidate. */
        double cumulative = 0;
        int nucleus = 0;
        do
        {
            cumulative += candidates[nucleus++].weight / total;
        } while (nucleus < kept && cumulative < sampler->settings.top_p);
        kept = nucleus;
        total = 0;

        for (int rank = 0; rank < kept; ++rank)
        {
            total += candidates[rank].weight;
        }
    }

    if (probabilities != NULL)
    {
        memset(probabilities, 0, (size_t)count * sizeof(double));
    }

    for (int rank = 0; rank < kept; ++rank)
    {
        candidates[rank].weight /= total;

        if (probabilities != NULL)
        {
            probabilities[candidates[rank].token_id] = candidates[rank].weight;
        }

        if (diagnostics != NULL)
        {
            if (rank < GENERATION_LOGITS_TOP_COUNT)
            {
                diagnostics->candidate_probabilities[rank] = candidates[rank].weight;
            }

            if (candidates[rank].weight > 0)
            {
                diagnostics->entropy -= candidates[rank].weight * log(candidates[rank].weight);
            }
        }
    }

    double uniform = random_unit_interval(sampler);
    double cumulative = 0;
    int selected = -1;
    int last_positive = -1;

    for (int rank = 0; rank < kept; ++rank)
    {
        if (candidates[rank].weight > 0)
        {
            last_positive = candidates[rank].token_id;
        }

        cumulative += candidates[rank].weight;

        if (uniform < cumulative)
        {
            selected = candidates[rank].token_id;
            break;
        }
    }

    /* Rounding can leave a final CDF a few ulps below 1. Never fall back to
       a zero-probability token whose exponential underflowed. */
    *token_id = selected < 0 ? last_positive : selected;

    if (diagnostics != NULL)
    {
        diagnostics->state_after = sampler->random_state;
        diagnostics->random_draw = true;
        diagnostics->uniform = uniform;
        diagnostics->top_k_count = top_k_count;
        diagnostics->top_p_count = kept;
        diagnostics->retained_mass = total / top_k_total;

        for (int rank = 0; rank < kept; ++rank)
        {
            if (candidates[rank].token_id == *token_id)
            {
                diagnostics->selected_probability = candidates[rank].weight;
                break;
            }
        }
    }

    free(candidates);

    return true;
}

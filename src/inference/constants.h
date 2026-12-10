#ifndef INFERENCE_CONSTANTS_H
#define INFERENCE_CONSTANTS_H

#include <stdint.h>

/*
 * Pinned model facts are validation requirements, not runtime tuning knobs.
 * Changing them alone does not add support for another model. Implementation
 * limits below are separate from the model's dimensions and position range.
 * Macros keep array bounds and CUDA device expressions compile-time constants
 * in both C17 and CUDA C++17.
 */

/* Original Hugging Face model and immutable asset revision. */
#define MODEL_ID "Qwen/Qwen3-0.6B"
#define MODEL_REVISION "c1899de289a04d12100db370d81485cdf75e47ca"
/* Vocabulary rows, including reserved/added-token slots. */
#define MODEL_VOCABULARY_SIZE 151936
/* Width of each residual-stream/embedding row. */
#define MODEL_HIDDEN_SIZE 1024
/* Width of each gated MLP's gate/up projections before projecting back. */
#define MODEL_INTERMEDIATE_SIZE 3072
/* Number of complete decoder blocks executed for every prediction. */
#define MODEL_LAYER_COUNT 28
/* Grouped-query attention: two query heads share each key/value head. */
#define MODEL_QUERY_HEAD_COUNT 16
#define MODEL_KV_HEAD_COUNT 8
/* Coordinates per head; RoPE pairs the two halves of this width. */
#define MODEL_HEAD_DIMENSION 128
/* Projection widths are derived, even though KV width equals hidden width. */
#define MODEL_QUERY_WIDTH (MODEL_QUERY_HEAD_COUNT * MODEL_HEAD_DIMENSION)
#define MODEL_KV_WIDTH (MODEL_KV_HEAD_COUNT * MODEL_HEAD_DIMENSION)
/* Configured RoPE position bound; not this implementation's cache capacity. */
#define MODEL_POSITION_LIMIT 40960
/* RoPE's frequency base and the additive stabilizer in all RMSNorms.
 * Keep double literals for exact config.json comparisons; CUDA casts to FP32. */
#define MODEL_ROPE_THETA 1000000.0
#define MODEL_RMS_NORM_EPSILON 1.0e-6
/* The pinned model's attention has no stochastic dropout. */
#define MODEL_ATTENTION_DROPOUT 0
/* <|im_end|> ends a chat turn; <|endoftext|> also stops generation.
 * Both count toward completion usage, but terminal EOS is not decoded. */
#define MODEL_IM_END_TOKEN_ID 151645
#define MODEL_END_OF_TEXT_TOKEN_ID 151643
/* The pinned tokenizer's generated reasoning-block delimiters. */
#define MODEL_THINK_TOKEN_ID 151667
#define MODEL_THINK_END_TOKEN_ID 151668

/* Shared native error-buffer capacity, including the terminating NUL. */
#define INFERENCE_ERROR_CAPACITY 512
#define MODEL_ERROR_CAPACITY INFERENCE_ERROR_CAPACITY
#define TOKENIZER_ERROR_CAPACITY INFERENCE_ERROR_CAPACITY
#define SAMPLER_ERROR_CAPACITY INFERENCE_ERROR_CAPACITY
/* Default prompt + reserved output capacity; --context-size overrides it. */
#define SERVER_DEFAULT_CONTEXT_SIZE 2048
/* Existing diagnostic/tokenizer names retain their public meaning. */
#define BLOCK_POSITION_LIMIT MODEL_POSITION_LIMIT
#define TOKENIZER_ID_LIMIT MODEL_VOCABULARY_SIZE
/* Maximum UTF-8 input, formatted prompt, or decoded text: 1 MiB. */
#define TOKENIZER_TEXT_LIMIT (1024 * 1024)
/* Default reserved output budget when max_tokens is omitted. */
#define GENERATION_DEFAULT_MAX_TOKENS 256
/* Raw-model candidates retained per inspected prompt/output position. This is
 * independent of sampling top_k; probabilities use the entire vocabulary. */
#define GENERATION_LOGITS_TOP_COUNT 20
/* Maximum combined K+V host capture, estimated before generation. JSON and
 * metadata add overhead; reject larger selections rather than truncating. */
#define KV_INSPECTION_RAW_BYTE_LIMIT (8 * 1024 * 1024)
/* Controlled-logits diagnostic bound, not a model dimension/output budget. */
#define SAMPLER_DRAW_LIMIT 1024

/* Pinned generation defaults. Explicit request settings override these. */
#define SAMPLING_DEFAULT_TOP_K 20
#define SAMPLING_THINKING_TEMPERATURE 0.6
#define SAMPLING_NON_THINKING_TEMPERATURE 0.7
#define SAMPLING_THINKING_TOP_P 0.95
#define SAMPLING_NON_THINKING_TOP_P 0.8
/* 2^53: divisor for mapping SplitMix64's upper 53 bits to double [0,1). */
#define SAMPLER_RANDOM_SCALE 9007199254740992.0
/* 2^53 - 1: largest integer all preceding integers can represent in FP64 JSON. */
#define JSON_MAX_SAFE_INTEGER 9007199254740991.0

/* FNV-1a 64-bit offset basis and prime for tokenizer spelling lookup. */
#define HASH_FNV1A_OFFSET UINT64_C(14695981039346656037)
#define HASH_FNV1A_PRIME UINT64_C(1099511628211)
/* SplitMix64's fixed additive increment and avalanche multipliers/shifts.
 * The tokenizer reuses the finalizer for token-pair hashes. These are exact
 * algorithm parameters, not tunable sampling settings or security guarantees. */
#define SPLITMIX64_INCREMENT UINT64_C(0x9E3779B97F4A7C15)
#define SPLITMIX64_MULTIPLIER_1 UINT64_C(0xBF58476D1CE4E5B9)
#define SPLITMIX64_MULTIPLIER_2 UINT64_C(0x94D049BB133111EB)
#define SPLITMIX64_SHIFT_1 30
#define SPLITMIX64_SHIFT_2 27
#define SPLITMIX64_SHIFT_3 31
/* Discard 11 low bits of a 64-bit result to retain FP64's 53 significant bits. */
#define SAMPLER_RANDOM_DISCARD_BITS 11

/* Model loader resource bounds, independent of serialized tensor dimensions. */
#define MODEL_CONFIG_BYTE_LIMIT (1024 * 1024) /* 1 MiB config.json ceiling. */
#define MODEL_TENSOR_NAME_CAPACITY 96         /* Longest supported tensor name + NUL fits. */
#define MODEL_WEIGHT_READ_BYTES 65536         /* 64 KiB BF16 conversion batch, on stack. */
/* Three global descriptors: embedding, optional tied head, and final norm.
 * Each layer adds the descriptors enumerated by BlockWeight in model.h. */
#define MODEL_GLOBAL_TENSOR_COUNT 3
/* Safetensors stores its JSON-header length as a little-endian uint64. */
#define SAFETENSORS_LENGTH_BYTES 8
/* This reader requires the padded header length to be divisible by 8. */
#define SAFETENSORS_HEADER_ALIGNMENT 8
#define SAFETENSORS_HEADER_BYTE_LIMIT (16 * 1024 * 1024) /* 16 MiB parser ceiling. */
/* Serialized BF16 occupies two octets; its bits become FP32's high 16 bits. */
#define BF16_ELEMENT_BYTES 2
#define BF16_TO_FP32_SHIFT 16

/* Byte-level BPE covers all octets. Non-direct bytes map above U+00FF. */
#define TOKENIZER_BYTE_COUNT 256
/* Inverse byte-to-Unicode mapping storage; mapped code points are below 512. */
#define TOKENIZER_BYTE_CODEPOINT_LIMIT 512
#define TOKENIZER_ASSET_BYTE_LIMIT (64 * 1024 * 1024) /* 64 MiB tokenizer.json. */
#define TOKENIZER_MERGE_LIMIT 1000000                 /* Parser allocation bound, not merge rank. */
#define TOKENIZER_ADDED_TOKEN_LIMIT 1024              /* Asset-entry allocation bound. */
#define TOKENIZER_INITIAL_ENCODING_CAPACITY 256       /* IDs; doubles as needed. */
#define TOKENIZER_MIN_TABLE_CAPACITY 16               /* Power-of-two open-addressed tables. */

/* One-dimensional CUDA launch size, not hidden width or generation budget. */
#define CUDA_THREADS_PER_BLOCK 256

/* Loopback HTTP defaults/resource bounds; they do not enable parallel decode. */
#define SERVER_DEFAULT_PORT 8080
#define SERVER_MAX_PORT 65535u                      /* Largest TCP port; zero requests an OS port. */
#define SERVER_WORKER_COUNT 8                       /* HTTP workers; only one generation is admitted. */
#define SERVER_REQUEST_TIMEOUT_MS 30000             /* Separate absolute header/body budgets. */
#define SERVER_HEADER_BYTE_LIMIT 16384              /* CivetWeb's 16 KiB HTTP-header bound. */
#define SERVER_BODY_BYTE_LIMIT TOKENIZER_TEXT_LIMIT /* 1 MiB decoded HTTP body. */

#endif

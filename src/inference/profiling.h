#ifndef INFERENCE_PROFILING_H
#define INFERENCE_PROFILING_H

/* Observe host work without adding CUDA synchronization. Begin/end ranges must
   balance in LIFO order on the same thread, including handled failure paths.
   Marks describe instantaneous outcomes and selected token IDs; kernel ranges
   cover host launch calls, not asynchronous GPU execution.
   Disabled builds keep the same call sites without an NVTX dependency. */
#ifndef TOKEN_TRAIL_ENABLE_NVTX
#define TOKEN_TRAIL_ENABLE_NVTX
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef TOKEN_TRAIL_ENABLE_NVTX
#include <stdio.h>
#include <string.h>
#include <nvtx3/nvToolsExt.h>

static inline void profiling_begin(const char *label)
{
    nvtxRangePushA(label);
}

static inline void profiling_end(void)
{
    nvtxRangePop();
}

static inline void profiling_mark(const char *label)
{
    nvtxMarkA(label);
}

static inline void profiling_mark_bytes(const char *label, uint64_t bytes)
{
    nvtxEventAttributes_t event = {0};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.messageType = NVTX_MESSAGE_TYPE_ASCII;
    event.message.ascii = label;
    event.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    event.payload.ullValue = bytes;
    nvtxMarkEx(&event);
}

static inline void profiling_tensor_loaded(const char *name, int rank, const uint64_t *shape, const char *dtype)
{
    char dimensions[64];

    if (rank == 2)
    {
        snprintf(dimensions, sizeof(dimensions), "%llu,%llu", (unsigned long long)shape[0],
                 (unsigned long long)shape[1]);
    }
    else
    {
        snprintf(dimensions, sizeof(dimensions), "%llu", (unsigned long long)shape[0]);
    }

    char label[256];
    snprintf(label, sizeof(label), "tensor.loaded[name=%s,shape=[%s],dtype=BF16->%s]", name, dimensions, dtype);
    profiling_begin(label);
}

static inline void profiling_tensor_gpu(const char *operation, const char *name, size_t bytes, bool complete,
                                        const char *dtype)
{
    char label[256];
    snprintf(label, sizeof(label), "tensor.gpu.%s[name=%s,%sdtype=%s,bytes=%zu]", operation, name,
             strcmp(operation, "copy") == 0 ? "direction=HtoD," : "", dtype, bytes);
    if (complete)
    {
        profiling_mark_bytes(label, (uint64_t)bytes);
    }
    else
    {
        profiling_begin(label);
    }
}

static inline void profiling_token_begin(int index)
{
    char label[32];
    snprintf(label, sizeof(label), "token[%d]", index);
    profiling_begin(label);
}

static inline void profiling_selected_token(int token)
{
    char label[64];
    snprintf(label, sizeof(label), "sampling.selected_token[id=%d]", token);
    nvtxEventAttributes_t event = {0};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.messageType = NVTX_MESSAGE_TYPE_ASCII;
    event.message.ascii = label;
    event.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    event.payload.ullValue = (uint64_t)token;
    nvtxMarkEx(&event);
}
#else
static inline void profiling_begin(const char *label)
{
    (void)label;
}

static inline void profiling_end(void)
{
}

static inline void profiling_mark(const char *label)
{
    (void)label;
}

static inline void profiling_tensor_loaded(const char *name, int rank, const uint64_t *shape, const char *dtype)
{
    (void)name;
    (void)rank;
    (void)shape;
    (void)dtype;
}

static inline void profiling_tensor_gpu(const char *operation, const char *name, size_t bytes, bool complete,
                                        const char *dtype)
{
    (void)operation;
    (void)name;
    (void)bytes;
    (void)complete;
    (void)dtype;
}

static inline void profiling_token_begin(int index)
{
    (void)index;
}

static inline void profiling_selected_token(int token)
{
    (void)token;
}
#endif

#endif

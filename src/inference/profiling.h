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

#ifdef __cplusplus
extern "C"
{
#endif
    uint32_t profiling_color_current(void);
    uint32_t profiling_color_push(uint32_t color);
    void profiling_color_pop(void);
#ifdef __cplusplus
}
#endif

static inline void profiling_begin(const char *label)
{
    uint32_t color = 0;

    if (strcmp(label, "prefill") == 0)
    {
        color = 0xFFFFFF00;
    }
    else if (strcmp(label, "sampling") == 0)
    {
        color = 0xFF00FF00;
    }
    else if (strcmp(label, "kernels execution") == 0)
    {
        color = 0xFF800080;
    }
    else if (strcmp(label, "thinking-tokens") == 0)
    {
        color = 0xFFFFA500;
    }
    else if (strcmp(label, "non-thinking-tokens") == 0)
    {
        color = 0xFF00FFFF;
    }
    else if (strncmp(label, "token[", 6) == 0 || strncmp(label, "generation[", 11) == 0)
    {
        color = 0xFFFF0000;
    }
    else if (strcmp(label, "model.load") == 0 || strncmp(label, "tensor.loaded[", 14) == 0 ||
             strncmp(label, "tensor.gpu.", 11) == 0)
    {
        color = 0xFF0000FF;
    }

    color = profiling_color_push(color);

    if (color == 0)
    {
        nvtxRangePushA(label);
        return;
    }

    nvtxEventAttributes_t event = {0};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.colorType = NVTX_COLOR_ARGB;
    event.color = color;
    event.messageType = NVTX_MESSAGE_TYPE_ASCII;
    event.message.ascii = label;
    nvtxRangePushEx(&event);
}

static inline void profiling_end(void)
{
    nvtxRangePop();
    profiling_color_pop();
}

static inline void profiling_mark(const char *label)
{
    uint32_t color = profiling_color_current();

    if (color == 0)
    {
        nvtxMarkA(label);
        return;
    }

    nvtxEventAttributes_t event = {0};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.colorType = NVTX_COLOR_ARGB;
    event.color = color;
    event.messageType = NVTX_MESSAGE_TYPE_ASCII;
    event.message.ascii = label;
    nvtxMarkEx(&event);
}

static inline void profiling_mark_bytes(const char *label, uint64_t bytes)
{
    nvtxEventAttributes_t event = {0};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.colorType = NVTX_COLOR_ARGB;
    event.color = 0xFF0000FF;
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
    uint32_t color = profiling_color_current();

    if (color != 0)
    {
        event.colorType = NVTX_COLOR_ARGB;
        event.color = color;
    }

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

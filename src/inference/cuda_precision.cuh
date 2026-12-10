#ifndef INFERENCE_CUDA_PRECISION_CUH
#define INFERENCE_CUDA_PRECISION_CUH

#include <cuda_bf16.h>

template <typename T> static __device__ __forceinline__ float scalar_float(T value)
{
    return value;
}

template <> __device__ __forceinline__ float scalar_float(__nv_bfloat16 value)
{
    return __bfloat162float(value);
}

template <typename T> static __device__ __forceinline__ T scalar_store(float value)
{
    return value;
}

template <> __device__ __forceinline__ __nv_bfloat16 scalar_store(float value)
{
    return __float2bfloat16_rn(value);
}

#endif

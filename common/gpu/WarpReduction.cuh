#pragma once
#include <cuda_runtime.h>
namespace ugkp { namespace gpu {
template<class R>
__device__ __forceinline__ R fullWarpSum(R value){
    for(int offset=16;offset;offset>>=1)value+=__shfl_xor_sync(0xffffffffu,value,offset);
    return value;
}
}}

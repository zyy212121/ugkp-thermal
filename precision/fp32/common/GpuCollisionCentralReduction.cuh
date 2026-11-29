#pragma once
#include "GpuCollisionCentralMoment.H"


template<int N>
__device__ void blockReduceCollisionMoments(float (&q)[N], float* scratch)
{
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    const int warps=(blockDim.x+31)/32;
    const int width=min(32,int(blockDim.x)-32*warp);
    // Every thread in the block contributes, including lanes returning from
    // different particle loops. Each shuffle must wait for those lanes.
    const unsigned mask=width==32 ? 0xffffffffu : (1u << width)-1u;
    for(int offset=16;offset;offset>>=1)
    {
        float other[N];
        #pragma unroll
        for(int k=0;k<N;++k)other[k]=__shfl_down_sync(mask,q[k],offset);
        if(lane+offset<width)mergeCollisionMomentGroup(q,other);
    }
    if(!lane)for(int k=0;k<N;++k)scratch[k*warps+warp]=q[k];
    __syncthreads();
    if(!warp)
    {
        for(int k=0;k<N;++k)q[k]=lane<warps?scratch[k*warps+lane]:0.0f;
        for(int offset=16;offset;offset>>=1)
        {
            float other[N];
            #pragma unroll
            for(int k=0;k<N;++k)other[k]=__shfl_down_sync(mask,q[k],offset);
            if(lane+offset<min(32,int(blockDim.x)))mergeCollisionMomentGroup(q,other);
        }
    }
}

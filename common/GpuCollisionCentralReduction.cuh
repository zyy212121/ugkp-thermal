#pragma once
#include "GpuCollisionCentralMoment.H"
#include <climits>

// The descending shuffle order is also the order of the floating-point
// central-moment tree. Only nodes with a path to lane zero need a merge.
template<int N,bool PoolCount=false>
__device__ __forceinline__ void reduceCollisionWarp(GpuReal (&q)[N], int inputs, unsigned mask)
{
    const int lane=threadIdx.x&31;
#if GPU_OPERATOR_THERMAL
    if constexpr (PoolCount && N==6 && sizeof(GpuReal)==sizeof(float))
    {
        if (inputs<=1) return;
        const unsigned live=__ballot_sync(mask, lane<inputs && collisionCountFromWord(q[5])!=0);
        if (!live) return;
    }
#endif
    for (int offset=16;offset;offset>>=1)
    {
        if (offset>=inputs) continue;
        GpuReal other[N];
        #pragma unroll
        for (int k=0;k<N;++k) other[k]=__shfl_down_sync(mask,q[k],offset);
        if (lane<offset && lane+offset<inputs) mergeCollisionMomentGroup<N,PoolCount>(q,other);
    }
}

template<int N,bool PoolCount=false>
__device__
#if GPU_OPERATOR_THERMAL
__forceinline__
#endif
void blockReduceCollisionMoments(GpuReal (&q)[N], GpuReal* scratch, int length=INT_MAX)
{
    const int lanes=min(int(blockDim.x),length);
    const int warp=threadIdx.x>>5, lane=threadIdx.x&31;
    const int warps=(lanes+31)/32;
    const int width=min(32,int(blockDim.x)-32*warp);
    const unsigned mask=width==32 ? 0xffffffffu : (1u<<width)-1u;
    if (warp<warps)
        reduceCollisionWarp<N,PoolCount>(q,min(32,lanes-32*warp),mask);
    if (warps<=1) return;

    if (!lane && warp<warps)
        for (int k=0;k<N;++k) scratch[k*warps+warp]=q[k];
    __syncthreads();
    if (!warp)
    {
        for (int k=0;k<N;++k) q[k]=lane<warps?scratch[k*warps+lane]:0.0f;
        reduceCollisionWarp<N,PoolCount>(q,warps,mask);
    }
}

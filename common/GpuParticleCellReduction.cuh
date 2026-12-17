#pragma once

__device__ __forceinline__ bool particleGroupLeader(int key)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned peers=__match_any_sync(__activemask(),key);
    return int(threadIdx.x%warpSize)==__ffs(peers)-1;
#else
    return true;
#endif
}

template<unsigned Width,class Combine>
__device__ __forceinline__ bool combineParticleCell(int c, Combine combine)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(Width>0 && Width<=32 && (Width&(Width-1))==0);
    const unsigned active=__activemask();
    const unsigned peers=__match_any_sync(active,c);
    const unsigned lane=threadIdx.x%warpSize;
    const unsigned self=1u<<lane;
    unsigned group=self;
    #pragma unroll
    for (unsigned size=2;size<=Width;size*=2)
    {
        const unsigned tile=(0xffffffffu>>(32-size))<<(lane&~(size-1));
        const unsigned joined=tile&peers;
        const unsigned other=joined&~group;
        if (other) combine(joined,__ffs(other)-1);
        group=joined;
    }
    return !(group&(self-1));
#else
    return true;
#endif
}

#pragma once
#include <cuda/atomic>

__device__ __forceinline__ bool particleGroupLeader(int key)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const unsigned peers=__match_any_sync(__activemask(),key);
    return int(threadIdx.x%warpSize)==__ffs(peers)-1;
#else
    return true;
#endif
}

template<int N,int Slots=8>
struct BlockKeySums
{
    int key[Slots];
    double value[Slots][N];
    __device__ __forceinline__ void clear()
    {
        for (int j=threadIdx.x;j<Slots;j+=blockDim.x)
        {
            key[j]=-1;
            for (int n=0;n<N;++n) value[j][n]=0;
        }
        __syncthreads();
    }
    __device__ __forceinline__ bool add(int k,const double (&x)[N])
    {
        for (int j=0;j<Slots;++j)
        {
            cuda::atomic_ref<int,cuda::thread_scope_block> slot(key[j]);
            int owner=slot.load(cuda::memory_order_relaxed);
            if (owner<0 && slot.compare_exchange_strong(owner,k,cuda::memory_order_relaxed)) owner=k;
            if (owner==k)
            {
                for (int n=0;n<N;++n)
                    cuda::atomic_ref<double,cuda::thread_scope_block>(value[j][n])
                        .fetch_add(x[n],cuda::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }
    template<class Flush>
    __device__ __forceinline__ void flush(Flush f)
    {
        __syncthreads();
        for (int j=threadIdx.x;j<Slots;j+=blockDim.x)
            if (key[j]>=0) f(key[j],value[j]);
    }
};

template<unsigned Width,class Combine>
__device__ __forceinline__ bool combineParticleCell(int c, Combine combine, bool dense=false)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    static_assert(Width>0 && Width<=32 && (Width&(Width-1))==0);
    const unsigned active=__activemask();
    const unsigned peers=__match_any_sync(active,c);
    const unsigned lane=threadIdx.x%warpSize;
    const unsigned self=1u<<lane;
    if constexpr (Width==32)
    {
        // Full same-key warps need no per-level key masks or leader searches.
        if (dense && peers==0xffffffffu)
        {
            #pragma unroll
            for (unsigned delta=1;delta<Width;delta*=2)
                combine(peers,lane^delta);
            return lane==0;
        }
    }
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

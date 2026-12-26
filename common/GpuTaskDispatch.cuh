#pragma once
#include <cooperative_groups.h>
#include "GpuHardwareReductionTile.cuh"

// The caller owns storage, capacity and reset. A reservation does not publish
// the payload. Consumers start after a kernel boundary or a grid barrier.
struct GpuTaskCursor
{
    int* next;

    __device__ __forceinline__ int reserve(int count=1) const
    {
        return atomicAdd(next,count);
    }

    // Every lane in a full, converged warp reserves the same span.
    __device__ __forceinline__ int reserveWarp(int count=1) const
    {
        const int slot=threadIdx.x%warpSize==0 ? reserve(count) : 0;
        return __shfl_sync(0xffffffffu,slot,0);
    }

    // The participating mask shares a cursor. Give each selected lane its
    // own index even when the mask has holes or excludes lane zero.
    __device__ __forceinline__ int reserveLane(unsigned active) const
    {
        const unsigned lane=threadIdx.x%warpSize;
        const int leader=__ffs(active)-1;
        int start=0;
        if (int(lane)==leader) start=reserve(__popc(active));
        start=__shfl_sync(active,start,leader);
        return start+__popc(active&((1u<<lane)-1));
    }

    __device__ __forceinline__ int reserveChecked(int capacity,bool valid=true) const
    {
        const int slot=reserve();
        if (slot<0 || slot>=capacity || !valid) asm("trap;");
        return slot;
    }
};

// The leader stages one task. All threads execute or skip it together.
// The second barrier protects shared storage before the next preparation.
template<class Context,class Operation>
__device__ __forceinline__ void runGpuBlockQueue
(GpuTaskCursor cursor,int count,Context& context,Operation& operation)
{
    __shared__ int task,valid;
    for (;;)
    {
        if (!threadIdx.x)
        {
            task=cursor.reserve();
            valid=task<count && operation.prepare(context,task);
        }
        __syncthreads();
        if (task>=count) return;
        if (valid) operation.execute(context,task);
        __syncthreads();
    }
}

struct GpuCooperativeWave
{
    bool wide;

    __device__ __forceinline__ static GpuCooperativeWave select(int count,int localLimit)
    {
        return {gridDim.x>1 && count>localLimit};
    }

    __device__ __forceinline__ bool participates() const
    {
        return wide || !blockIdx.x;
    }

    __device__ __forceinline__ int stride() const
    {
        return int(blockDim.x)*(wide ? int(gridDim.x) : 1);
    }

    __device__ __forceinline__ void sync() const
    {
        if (wide) cooperative_groups::this_grid().sync();
        else __syncthreads();
    }

    __device__ __forceinline__ bool any(bool condition,int& word,int tag) const
    {
        const int flag=__syncthreads_or(condition);
        if(!wide) return flag!=0;
        if(flag && threadIdx.x==0) atomicExch(&word,tag);
        sync();
        return word==tag;
    }
};

template<class F>
__device__ __forceinline__ void visitParticleReductionTiles(int count,int tile,F visit)
{
    const int tasks=reductionTileCount(count,tile);
    for(int j=blockIdx.x;j<tasks;j+=gridDim.x)
    {
        const auto span=reductionTileRange(0,count,j,tile);
        for(int k=span.begin+threadIdx.x;k<span.end;k+=blockDim.x) visit(k);
    }
}

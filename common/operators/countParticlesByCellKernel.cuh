#pragma once
#include "../wall/GpuColdWall1DHandles.cuh"

template<bool WarpAggregated>
__device__ __forceinline__ int reserveParticleCellSlot(int* next, int c, bool valid)
{
    int rank = -1;
#if __CUDA_ARCH__ >= 700
    if constexpr (WarpAggregated)
    {
        const unsigned activeMask = __activemask();
        const unsigned validMask = __ballot_sync(activeMask, valid);
        if (valid)
        {
            const unsigned groupMask = __match_any_sync(validMask, c);
            const int lane = threadIdx.x & 31;
            const int leader = __ffs(groupMask) - 1;
            int first = 0;
            if (lane == leader)
            {
                first = atomicAdd(next + c, __popc(groupMask));
            }
            first = __shfl_sync(groupMask, first, leader);
            rank = first + __popc(groupMask & ((1u << lane) - 1u));
        }
    }
    else
#endif
    if (valid)
    {
        rank = atomicAdd(next + c, 1);
    }
    return rank;
}

template<bool WarpAggregated, bool SurvivorsOnly = false>
__global__ void countParticlesByCellKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < nParticles; i += blockDim.x*gridDim.x)
    {
        const int c = s.pCellId[i];
        const bool valid = (SurvivorsOnly ? s.pStatus[i] == 1 : s.pStatus[i] != 0) && c >= 0 && c < s.nCells;
        if constexpr (SurvivorsOnly)
        {
            if (!valid) Foam::gpuWall::releaseColdWall1DHandle(s, i);
        }

        // The inactive cell-ID array is scratch until the next payload gather.
        s.compactPCellId[i] = reserveParticleCellSlot<WarpAggregated>(s.cellParticleCount, c, valid);
    }
}

__global__ void initialiseParticleCellWritesKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int stride = blockDim.x*gridDim.x;
    for (int c = blockIdx.x*blockDim.x + threadIdx.x; c < s.nCells; c += stride)
    {
        s.cellParticleWrite[c] = s.cellParticleOffset[c];
    }
}

template<bool PublishPrefix, bool Direct = false, bool WarpAggregated = false>
__global__ void scatterRankedParticlesByCellKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if constexpr (PublishPrefix)
        if (ugkp::diagnostics::hasFatal(s.diagnostics)) return;
    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < nParticles; i += blockDim.x*gridDim.x)
    {
        const int c = s.pCellId[i];
        int pos = -1;
        if constexpr (Direct)
        {
            static_assert(PublishPrefix);
            const bool valid = s.pStatus[i] == 1 && c >= 0 && c < s.nCells;
            if (!valid) Foam::gpuWall::releaseColdWall1DHandle(s, i);
            pos = reserveParticleCellSlot<WarpAggregated>(s.cellParticleWrite, c, valid);
        }
        else
        {
            const int rank = s.compactPCellId[i];
            if (rank >= 0) pos = s.cellParticleOffset[c] + rank;
        }
        if (pos >= 0)
        {
            if (pos < s.cellParticleOffset[c + 1])
            {
                if (!PublishPrefix || !s.csrHeavyReductionEnabled) s.sortedParticleIndex[pos]=i;
            }
            else if constexpr (PublishPrefix) asm("trap;");
        }
        if constexpr (PublishPrefix)
            indexDenseParticleSlot(s,i,pos,*s.preBaseParticleCountDevice);
    }
}

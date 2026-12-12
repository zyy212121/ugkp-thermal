#pragma once
#include "ParticleBaseSlot.H"
#include "GpuPoolMomentOperations.cuh"
#include "GpuCollisionProbability.cuh"

#if GPU_POOL_STATIC_DIRECTORY
template<bool DirectParticleIndex, bool AddToExistingPool, bool HeavyReductionEnabled>
__global__ void accumulatePoissonPoolSplitSegmentByCellKernel
#else
template<bool DirectParticleIndex, bool AddToExistingPool>
__global__ void accumulatePoissonPoolSplitSegmentKernel
#endif
(
    DeviceState* sp,
    const GPU_OPERATOR_TIME dt
)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x;

    if (c >= s.nCells)
    {
        return;
    }

    const int start = DirectParticleIndex
      ? s.preBaseCellOffset[c] : s.cellParticleOffset[c];
    const int end = DirectParticleIndex
      ? s.preBaseCellOffset[c + 1] : s.cellParticleOffset[c + 1];
    if (start >= end) return;
#if GPU_POOL_STATIC_DIRECTORY
    if constexpr (HeavyReductionEnabled) return;
#else
    if (s.csrHeavyReductionEnabled != 0) return;
#endif
#ifdef UGKP_PRESELECT_POISSON_POOL
    if (!s.poissonPoolSampleTargetCount[c]) return;
#endif
    const GPU_OPERATOR_REAL prob = s.poissonCellCollisionProbability[c];
    if (prob <= GPU_OPERATOR_R(0.0)) return;
    GpuReal sums[6] = {};
    for (unsigned int cursor = static_cast<unsigned int>(start) + threadIdx.x;
         cursor < static_cast<unsigned int>(end); cursor += blockDim.x)
    {
        const int pos = static_cast<int>(cursor);
        const int i = DirectParticleIndex
          ? ugkp::particleBaseSlot(s, pos)
          : s.sortedParticleIndex[pos];
        accumulateOnePoolParticle<true>
        (s, c, i, prob, sums[0], sums[1], sums[2], sums[3], sums[4], sums[5]);
    }

    extern __shared__ GpuReal energyScratch[];
    reducePoolMoments<GPU_POOL_SPLIT_REDUCTION_TOPOLOGY>(sums, energyScratch,end-start);
    if (threadIdx.x == 0) publishPoolCell<AddToExistingPool>(s, c, sums);
}

#pragma once
#include "GpuPoolMomentOperations.cuh"
#include "GpuCollisionProbability.cuh"

#if GPU_POOL_STATIC_DIRECTORY
template<bool HeavyReductionEnabled>
#endif
__global__ void accumulatePoissonPoolParticlesByCellKernel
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

    const int start = s.cellParticleOffset[c];
    const int end = s.cellParticleOffset[c + 1];
    if (start >= end) return;
#if GPU_POOL_STATIC_DIRECTORY
    if constexpr (HeavyReductionEnabled)
    {
        return;
    }
#else
    if (s.csrHeavyReductionEnabled != 0)
    {
        return;
    }

#endif
#ifdef UGKP_PRESELECT_POISSON_POOL
    if (!s.poissonPoolSampleTargetCount[c]) return;
#endif
    const GPU_OPERATOR_REAL prob = s.poissonCellCollisionProbability[c];

    if (prob <= GPU_OPERATOR_R(0.0))
    {
        return;
    }

    GpuReal mass = GPU_OPERATOR_R(0.0);
    GpuReal momX = GPU_OPERATOR_R(0.0);
    GpuReal momY = GPU_OPERATOR_R(0.0);
    GpuReal momZ = GPU_OPERATOR_R(0.0);
    GpuReal energy = GPU_OPERATOR_R(0.0);
    GpuReal count = GPU_OPERATOR_R(0.0);

    for (unsigned int cursor = static_cast<unsigned int>(start) + threadIdx.x;
         cursor < static_cast<unsigned int>(end); cursor += blockDim.x)
    {
        const int pos = static_cast<int>(cursor);
        const int i = s.sortedParticleIndex[pos];

        accumulateOnePoolParticle<true>
        (s, c, i, prob, mass, momX, momY, momZ, energy, count);

    }

    GpuReal sums[6] = {mass, momX, momY, momZ, energy, count};

    extern __shared__ GpuReal energyScratch[];
    reducePoolMoments<PoolReductionTopology::sharedTree>(sums, energyScratch,end-start);
    if (threadIdx.x == 0) publishPoolCell<false>(s, c, sums);
}

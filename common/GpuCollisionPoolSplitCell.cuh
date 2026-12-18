#pragma once
#include <algorithm>
#include "ParticleBaseSlot.H"
#include "GpuPoolMomentOperations.cuh"
#include "GpuCollisionProbability.cuh"

template<bool DirectParticleIndex, bool AddToExistingPool, bool HeavyReductionEnabled>
__global__ void accumulatePoissonPoolSplitSegmentByCellKernel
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
    if constexpr (HeavyReductionEnabled) return;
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
    reducePoolMoments<PoolReductionTopology::sharedTree>(sums, energyScratch,end-start);
    if (threadIdx.x == 0) publishPoolCell<AddToExistingPool>(s, c, sums);
}

int launchSplitPrePoissonPoolLightReduction
(
    DeviceState* s,
    const GPU_OPERATOR_TIME dt,
    const int block,
    const size_t sharedBytes,
    cudaStream_t stream
)
{
    accumulatePoissonPoolSplitSegmentByCellKernel<true, false, false>
        <<<s->nCells, block, sharedBytes,stream>>>(s->deviceState, dt);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("split-Dpre Base collision-pool launch", err);
        return 1;
    }

    if (s->preInjectionSegmentActive != 0)
    {
        accumulatePoissonPoolSplitSegmentByCellKernel<false, true, false>
            <<<s->nCells, block, sharedBytes,stream>>>(s->deviceState, dt);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("split-Dpre Injection collision-pool launch", err);
            return 1;
        }
    }
    return 0;
}

inline cudaError_t lightPoolBlocksPerSm(int* count,const int block,const size_t sharedBytes)
{
    int full=0,split=0;
    cudaError_t err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&full,
        accumulatePoissonPoolParticlesByCellKernel<false>,block,sharedBytes);
    if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&split,
        accumulatePoissonPoolSplitSegmentByCellKernel<true,false,false>,block,sharedBytes);
    *count=std::min(full,split);
    return err;
}

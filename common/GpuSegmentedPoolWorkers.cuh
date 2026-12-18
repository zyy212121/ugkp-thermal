#pragma once
#include <algorithm>
#include "GpuPoolMomentOperations.cuh"
#include "CsrPersistentQueue.cuh"
#include "HeavyDirectoryKind.H"
#include "GpuCollisionPoolTarget.cuh"

template<bool PoissonMode
    , HeavyDirectoryKind DirectoryKind = HeavyDirectoryKind::full
>
struct CsrPoolOperation
{
    CsrReductionTask* current;
    GPU_OPERATOR_REAL* probability;
    GpuReal* collisionWarpPartials;
    __device__ bool prepare(DeviceState& s, const int task)
    {
        *current = s.csrReductionTasks[task];
        if constexpr (PoissonMode)
        {
#ifdef UGKP_PRESELECT_POISSON_POOL
            if (!s.poissonPoolSampleTargetCount[current->cell])
            {
                if (s.csrCellTaskCount[current->cell] > 1) zeroPoolPartial(s, task);
                return false;
            }
#endif
            *probability = s.poissonCellCollisionProbability[current->cell];
        }
        else *probability = GPU_OPERATOR_R(1.0);
        return true;
    }
    __device__ void execute(DeviceState& s, const int task)
    {
        const CsrReductionTask& descriptor = *current;
        const GPU_OPERATOR_REAL collisionProbability = *probability;
        const int c = descriptor.cell;
            if (PoissonMode && collisionProbability <= GPU_OPERATOR_R(0.0))
            {
                if (threadIdx.x == 0 && s.csrCellTaskCount[c] > 1)
                {
                    zeroPoolPartial(s, task);
                }
                return;
            }
            GpuReal sums[6];
            if constexpr (DirectoryKind == HeavyDirectoryKind::splitBaseAndInjection)
            {
                accumulateCsrSplitLogicalPoolTask<PoissonMode>
                (
                    s, c, descriptor.range.begin, descriptor.range.end,
                    collisionProbability, sums, collisionWarpPartials
                );
            }
            else
            {
                constexpr bool directParticleIndex =
                    DirectoryKind == HeavyDirectoryKind::baseOnly;
                accumulateCsrHeavyPoolTask<PoissonMode>
                (
                    s, c, descriptor.range.begin, descriptor.range.end,
                    directParticleIndex, collisionProbability,
                    sums, collisionWarpPartials
                );
            }
            if (threadIdx.x == 0)
            {
                if (s.csrCellTaskCount[c] == 1)
                {
                    publishPoolCell<false>(s, c, sums);
                    preparePoissonPoolSamplingCell(s, c);
                }
                else
                {
                    publishPoolPartial(s, task, sums);
                }
            }

    }
};

template<bool PoissonMode
    , HeavyDirectoryKind DirectoryKind = HeavyDirectoryKind::full
>
__global__ void accumulateCsrSegmentedPoolTasksPersistentKernel
(DeviceState* sp, const GPU_OPERATOR_TIME dt)
{
    DeviceState& s = *sp;
    __shared__ CsrReductionTask descriptor;
    __shared__ GPU_OPERATOR_REAL probability;
    extern __shared__ GpuReal collisionWarpPartials[];
    CsrPoolOperation<PoissonMode
        , DirectoryKind
    > operation
        {&descriptor, &probability, collisionWarpPartials};
    runCsrPersistentQueue(s, *s.csrHeavyTaskCount, operation);
}

struct CsrPoolFinalizeOperation
{
    GpuReal* collisionWarpPartials;
    __device__ bool prepare(DeviceState&, int) { return true; }
    __device__ void execute(DeviceState& s, const int multiIndex)
    {
    const int c = s.csrMultiTaskCellList[multiIndex];

    if (s.csrCellTaskCount[c] == 1) return;
        GpuReal sums[6] = {};
        const int firstTask = s.csrCellTaskOffset[c];
        const int endTask = firstTask + s.csrCellTaskCount[c];
        for (int task = firstTask + threadIdx.x; task < endTask; task += blockDim.x)
        {
            GpuReal other[6];
            for(int k=0;k<6;++k)other[k]=s.csrCollisionPartials[8u*size_t(task)+k];
            mergeCollisionMomentGroup<6,true>(sums,other);
        }
        reducePoolMoments<PoolReductionTopology::warpComponents>(sums, collisionWarpPartials);
        if (threadIdx.x == 0)
        {
            publishPoolCell<false>(s, c, sums);
                    preparePoissonPoolSamplingCell(s, c);
        }

    }
};

__global__ void finalizeCsrSegmentedPoolCellsKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    extern __shared__ GpuReal collisionWarpPartials[];
    CsrPoolFinalizeOperation operation{collisionWarpPartials};
    runCsrCellFolds(s,operation);
}

#ifndef UGKP_POOL_REDUCTION_DEVICE_ONLY
int launchCsrSegmentedPoolReduction
(
    DeviceState* s,
    const GPU_OPERATOR_TIME dt,
    const bool poissonMode,
    const int block,
    cudaStream_t stream=nullptr
)
{
    if (s->csrHeavyReductionEnabled == 0 || s->particleCapacity <= 0)
    {
        return 0;
    }
    cudaError_t err = cudaSuccess;
    err = resetCsrPersistentQueue(s,stream);
    if (err != cudaSuccess)
    {
        setLastError("reset CSR persistent queue", err);
        return 1;
    }
    const int warpCount = (block + 31)/32;
    const size_t sharedBytes =
        6u*static_cast<size_t>(warpCount)*sizeof(GpuReal);
    if (poissonMode)
    {
        if (s->csrReductionDirectoryKind == static_cast<int>(HeavyDirectoryKind::full))
        {
            accumulateCsrSegmentedPoolTasksPersistentKernel<true, HeavyDirectoryKind::full>
                <<<s->csrHeavyWorkerGrid, block, sharedBytes,stream>>>(s->deviceState, dt);
        }
        else if (s->csrReductionDirectoryKind == static_cast<int>(HeavyDirectoryKind::baseOnly))
        {
            accumulateCsrSegmentedPoolTasksPersistentKernel<true, HeavyDirectoryKind::baseOnly>
                <<<s->csrHeavyWorkerGrid, block, sharedBytes,stream>>>(s->deviceState, dt);
        }
        else
        {
            accumulateCsrSegmentedPoolTasksPersistentKernel<true, HeavyDirectoryKind::splitBaseAndInjection>
                <<<s->csrHeavyWorkerGrid, block, sharedBytes,stream>>>(s->deviceState, dt);
        }
    }
    else
    {
        if (s->csrReductionDirectoryKind == static_cast<int>(HeavyDirectoryKind::full))
        {
            accumulateCsrSegmentedPoolTasksPersistentKernel<false, HeavyDirectoryKind::full>
                <<<s->csrHeavyWorkerGrid, block, sharedBytes,stream>>>(s->deviceState, dt);
        }
        else if (s->csrReductionDirectoryKind == static_cast<int>(HeavyDirectoryKind::baseOnly))
        {
            accumulateCsrSegmentedPoolTasksPersistentKernel<false, HeavyDirectoryKind::baseOnly>
                <<<s->csrHeavyWorkerGrid, block, sharedBytes,stream>>>(s->deviceState, dt);
        }
        else
        {
            accumulateCsrSegmentedPoolTasksPersistentKernel<false, HeavyDirectoryKind::splitBaseAndInjection>
                <<<s->csrHeavyWorkerGrid, block, sharedBytes,stream>>>(s->deviceState, dt);
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("CSR segmented pool worker launch", err);
        return 1;
    }
    const int finalizeGrid = csrCellFoldGrid(*s);
    finalizeCsrSegmentedPoolCellsKernel
        <<<finalizeGrid, block, sharedBytes,stream>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("finalizeCsrSegmentedPoolCellsKernel launch", err);
        return 1;
    }
    return 0;
}

inline cudaError_t segmentedPoolBlocksPerSm(int* count,const int block,const size_t sharedBytes)
{
    int full=0,base=0,split=0;
    cudaError_t err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&full,
        accumulateCsrSegmentedPoolTasksPersistentKernel<true,HeavyDirectoryKind::full>,block,sharedBytes);
    if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&base,
        accumulateCsrSegmentedPoolTasksPersistentKernel<true,HeavyDirectoryKind::baseOnly>,block,sharedBytes);
    if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&split,
        accumulateCsrSegmentedPoolTasksPersistentKernel<true,HeavyDirectoryKind::splitBaseAndInjection>,block,sharedBytes);
    *count=std::min(full,std::min(base,split));
    return err;
}

#endif

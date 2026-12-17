#pragma once


#include "GpuParticleDirectoryHostPolicy.cuh"
#include "GpuParticleDirectoryGraph.cuh"

int countParticleCellRanks(DeviceState* s,const int block,bool survivorsOnly,cudaStream_t stream)
{
    const int cellGrid = (s->nCells + 1 + block - 1)/block;
    clearParticleCellBinsKernel<<<cellGrid, block,0,stream>>>(s->deviceState);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("clearParticleCellBinsKernel launch", err);
        return 1;
    }

    if (s->csrWarpAggregatedBinning != 0)
    {
        if (survivorsOnly)
            countParticlesByCellKernel<true, true><<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
        else
            countParticlesByCellKernel<true>
            <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    else
    {
        if (survivorsOnly)
            countParticlesByCellKernel<false, true><<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
        else
            countParticlesByCellKernel<false>
            <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("countParticlesByCellKernel launch", err);
        return 1;
    }

    return 0;
}

int submitFullParticleDirectory(DeviceState* s,const int block,bool survivorsOnly,cudaStream_t stream)
{
    const bool direct = survivorsOnly && s->preBaseDirectoryReady;
    if (!direct && countParticleCellRanks(s,block,survivorsOnly,stream)) return 1;
    cudaError_t err = cub::DeviceScan::ExclusiveSum
    (
        s->cellScanTempStorage,
        s->cellScanTempBytes,
        s->cellParticleCount,
        s->cellParticleOffset,
        s->nCells + 1,stream
    );
    if (err != cudaSuccess)
    {
        setLastError("cell particle count exclusive scan", err);
        return 1;
    }

    if (survivorsOnly)
    {
        static_assert(!postTransportFusePayload);
        const int cellGrid = (s->nCells + 1 + block - 1)/block;
        prepareDenseParticlePrefixKernel<<<cellGrid,block,0,stream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("prepare dense particle prefix",err);
            return 1;
        }
        if (!direct)
            scatterRankedParticlesByCellKernel<true>
                <<<s->particleWorkGrid,s->particleBlockThreads,0,stream>>>(s->deviceState);
        else if (s->csrWarpAggregatedBinning)
            scatterRankedParticlesByCellKernel<true,true,true>
                <<<s->particleWorkGrid,s->particleBlockThreads,0,stream>>>(s->deviceState);
        else
            scatterRankedParticlesByCellKernel<true,true>
                <<<s->particleWorkGrid,s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    else scatterRankedParticlesByCellKernel<false>
        <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("scatterRankedParticlesByCellKernel launch", err);
        return 1;
    }
    return 0;
}

int binParticlesByCell(DeviceState* s,const int block,const bool survivorsOnly=false)
{
    selectParticleDirectory(s,false);
    s->csrTasksReady=0;
    const auto submit = [&](cudaStream_t stream)
    {
        return submitFullParticleDirectory(s,block,survivorsOnly,stream);
    };
    if (survivorsOnly && !s->preBaseDirectoryReady)
    {
        if (submit(ugkp::gpu::particleRecordingStream(s))) return 1;
    }
    else if (submitParticleDirectoryGraph(s,survivorsOnly?1:0,block,submit)) return 1;
    const auto source=survivorsOnly ? CsrReductionTaskSource::splitBaseDirect
                                    : CsrReductionTaskSource::fullIndexed;
    return prepareParticleDirectoryTasks(s,block,fullParticleDirectoryKind(),source);
}

#if GPU_DIRECTORY_HAS_BASE_ONLY
int prepareSourceFreeSplitPreDirectory(DeviceState* s)
{
    cudaError_t err = cudaMemsetAsync
    (
        s->cellParticleOffset,
        0,
        static_cast<size_t>(s->nCells + 1)*sizeof(int),ugkp::gpu::particleRecordingStream(s)
    );
    if (err != cudaSuccess)
    {
        setLastError("reset source-free split-Dpre injection offsets", err);
        return 1;
    }

    s->preInjectionSegmentActive = 0;
    s->useSplitPreDirectory = 1;
    return 0;
}
#endif

int submitSplitParticleDirectory(DeviceState* s,const int block,cudaStream_t stream)
{
    const int cellGrid = (s->nCells + 1 + block - 1)/block;
    if (clearParticleInjectionBins(s, cellGrid, block,stream) != 0) return 1;
    cudaError_t err = cudaSuccess;

    if (s->nBoundarySources == 0)
    {
        return 0;
    }

    if (s->csrWarpAggregatedBinning != 0)
    {
        countSplitPreInjectionParticlesKernel<true>
            <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    else
    {
        countSplitPreInjectionParticlesKernel<false>
            <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("count split-Dpre injection particles launch", err);
        return 1;
    }

    err = cub::DeviceScan::ExclusiveSum
    (
        s->cellScanTempStorage,
        s->cellScanTempBytes,
        s->cellParticleCount,
        s->cellParticleOffset,
        s->nCells + 1,stream
    );
    if (err != cudaSuccess)
    {
        setLastError("split-Dpre injection count exclusive scan", err);
        return 1;
    }

    if (initialiseParticleInjectionWrites(s, cellGrid, block,stream) != 0) return 1;
    if (s->csrWarpAggregatedBinning != 0)
    {
        scatterSplitPreInjectionParticlesKernel<true>
            <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    else
    {
        scatterSplitPreInjectionParticlesKernel<false>
            <<<s->particleWorkGrid, s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("scatter split-Dpre injection particles launch", err);
        return 1;
    }

    return 0;
}

int preparePreTransportParticleDirectory(DeviceState* s, const int block)
{
    if
    (
        !splitParticleDirectoryEnabled(s)
     || s->preBaseDirectoryReady == 0
    )
    {
        return binParticlesByCell(s, block);
    }

#if GPU_DIRECTORY_HAS_BASE_ONLY


    if (s->nBoundarySources == 0) return prepareSourceFreeSplitPreDirectory(s);
#endif
    selectParticleDirectory(s, true);
    s->csrTasksReady = 0;

    if(submitParticleDirectoryGraph(s,2,block,
        [&](cudaStream_t stream){return submitSplitParticleDirectory(s,block,stream);}))return 1;
    return prepareParticleDirectoryTasks(s,block,splitParticleDirectoryKind());
}



int prepareParticleDirectoryAndSchedule(DeviceState* s, const int block)
{
    if (s->csrCellLocalPathEnabled == 0) return 0;
    return preparePreTransportParticleDirectory(s, block);
}

int buildSplitPreDirectory(DeviceState* s, const int block)
{
    return preparePreTransportParticleDirectory(s, block);
}

int buildPostTransportDirectory(DeviceState* s, const int block)
{
    return binParticlesByCell(s, block, true);
}

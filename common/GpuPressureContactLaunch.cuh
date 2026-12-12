#pragma once
#include "GpuParticleExecutionContext.H"

template<bool SurvivorsOnly>
inline cudaError_t markPressureContactCells(DeviceState* s, cudaStream_t stream)
{
    auto err = cudaMemsetAsync(s->pressureCellHasContact, 0, std::size_t(s->nCells)*sizeof(int), stream);
    if (err != cudaSuccess) return err;
    markPressureContactCellsKernel<SurvivorsOnly><<<s->particleWorkGrid,s->particleBlockThreads,0,stream>>>(s->deviceState);
    return cudaGetLastError();
}

#include "GpuPressureTileProjection.cuh"
template<bool FullMoments>
struct ContactAwarePressureLaunch
{
    static cudaError_t limit(DeviceState* s,PressureTime dt,int grid,int block)
    {
        auto err=ConstrainedPressureLaunch<FullMoments>::limit(s,dt,grid,block);
        if(err!=cudaSuccess || s->csrCellLocalPathEnabled)return err;
        return markPressureContactCells<false>(s,ugkp::gpu::particleRecordingStream(s));
    }
    static cudaError_t project(DeviceState* s,PressureTime dt,int grid,int block,int threads,bool split,bool compact)
    {
        const size_t shared=(FullMoments?7u:4u)*static_cast<size_t>((threads+31)/32)*sizeof(PressureReal);
        cudaError_t err=cudaSuccess;
        if(s->csrHeavyReductionEnabled && s->particleCapacity>0)
            err=split?launchPressureProjectionTiles<FullMoments,true,false>(s,dt,block)
                :compact?launchPressureProjectionTiles<FullMoments,false,true>(s,dt,block)
                :launchPressureProjectionTiles<FullMoments,false,false>(s,dt,block);
        else
        {
            if(split)applyContactAwarePressureProjectionKernel<FullMoments,true>
                <<<s->nCells,threads,shared,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState,dt);
            else if(compact)applyContactAwarePressureProjectionKernel<FullMoments,false,true>
                <<<s->nCells,threads,shared,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState,dt);
            else applyContactAwarePressureProjectionKernel<FullMoments,false>
                <<<s->nCells,threads,shared,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState,dt);
            err=cudaGetLastError();
        }
        if(err!=cudaSuccess)return err;
        // Each free cell has one independent face sum. Compute neighboring
        // cells in neighboring lanes after the constrained cells are known.
        preparePressureProjectionCacheKernel<true>
            <<<grid,block,0,ugkp::gpu::particleRecordingStream(s)>>>
            (s->deviceState,dt,s->pressureCellHasContact);
        err=cudaGetLastError();if(err!=cudaSuccess)return err;
        if(compact)applyFreePressureProjectionParticlesKernel<true>
            <<<s->particleWorkGrid,s->particleBlockThreads,0,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState);
        else applyFreePressureProjectionParticlesKernel<false>
            <<<s->particleWorkGrid,s->particleBlockThreads,0,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState);
        return cudaGetLastError();
    }
    static cudaError_t projectUnsorted(DeviceState* s,PressureTime dt,int grid,int block)
    {
        preparePressureProjectionCacheKernel<<<grid,block,0,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState,dt);
        auto err=cudaGetLastError();if(err!=cudaSuccess)return err;
        applyContactAwarePressureUnsortedKernel<FullMoments>
            <<<s->particleWorkGrid,s->particleBlockThreads,0,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState);
        err=cudaGetLastError();if(err!=cudaSuccess)return err;
        publishContactPressureMomentsKernel<FullMoments><<<grid,block,0,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState);
        return cudaGetLastError();
    }
};

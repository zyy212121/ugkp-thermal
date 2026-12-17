#pragma once
#include "GpuParticleExecutionContext.H"


inline void setParticleWorkGridFromResidency(DeviceState* s, const int residentBlocks)
{
    s->particleWorkGrid = particleWorkBlocks(s->particleCapacity, s->particleBlockThreads,
        s->multiprocessorCount*residentBlocks);
}

template<class BinningKernel>
int queryParticleKernelResidency
(DeviceState* s, BinningKernel binningKernel, int& residentBlocks)
{
    // Tracking has its own occupancy-sized launch. The ordinary particle
    // passes use grid-stride loops and may have many more resident blocks.
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor
        (&residentBlocks, binningKernel, s->particleBlockThreads, 0);
    if (err != cudaSuccess)
    {
        setLastError("particle binning occupancy query", err);
        return 1;
    }
    if (residentBlocks <= 0)
    {
        setLastErrorText("selected particle block has zero binning occupancy");
        return 1;
    }
    return 0;
}



inline int configureTrackingWorkGrid(DeviceState* s)
{
    const int width=particleFlightThreads(s);
    int residentBlocks = 0;
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor
    (
        &residentBlocks,
        s->particleTrackingKernel,
        width,
        0
    );
    if (err != cudaSuccess)
    {
        setLastError("tracking launch occupancy query", err);
        return 1;
    }
    if (residentBlocks <= 0)
    {
        setLastErrorText("selected particle block has zero tracking occupancy");
        return 1;
    }
    const int resident=s->multiprocessorCount*residentBlocks;
    s->trackingWorkGrid = splitPackingFlightPreview && s->jammingPressureEnabled
        ? particleWorkBlocks(s->particleCapacity,width,resident)
        : particleStreamingBlocks(s,resident);
    std::fprintf(stderr,
        "Tracking geometry: B2=%d blocksPerSM=%d grid=%d\n",
        width, residentBlocks, s->trackingWorkGrid);
    return 0;
}



inline cudaError_t launchParticleTracking(DeviceState* s, GPU_OPERATOR_TIME dt)
{
    const auto stream=ugkp::gpu::particleRecordingStream(s);
    const auto pressure=settlePackingBed<true>(s,stream,dt);
    if (pressure!=cudaSuccess) return pressure;
    const auto admission=preparePackingReception<true>(s,dt,stream);
    if (admission!=cudaSuccess) return admission;
    void* args[] = {&s->deviceState, &dt};
    return cudaLaunchKernel(s->particleTrackingKernel,
        dim3(s->trackingWorkGrid),dim3(particleFlightThreads(s)),args,0,stream);
}

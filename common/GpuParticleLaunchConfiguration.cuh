#pragma once
#include "GpuParticleExecutionContext.H"


inline void setParticleWorkGridFromResidency(DeviceState* s, const int residentBlocks)
{
    const int capacityGrid =
        s->particleCapacity/s->particleBlockThreads
        + (s->particleCapacity % s->particleBlockThreads != 0);
    const int saturationGrid = s->multiprocessorCount*residentBlocks;
    s->particleWorkGrid = capacityGrid < saturationGrid ? capacityGrid : saturationGrid;
}

template<class BinningKernel>
int queryParticleKernelResidency
(DeviceState* s, BinningKernel binningKernel, int& residentBlocks)
{
    int trackingBlocks = 0;
    int binningBlocks = 0;
    cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor
        (&trackingBlocks, s->particleTrackingKernel, s->particleBlockThreads, 0);
    if (err == cudaSuccess)
        err = cudaOccupancyMaxActiveBlocksPerMultiprocessor
            (&binningBlocks, binningKernel, s->particleBlockThreads, 0);
    if (err != cudaSuccess)
    {
        setLastError("particle launch occupancy query", err);
        return 1;
    }
    if (trackingBlocks <= 0 || binningBlocks <= 0)
    {
        setLastErrorText("selected particle block has zero kernel occupancy");
        return 1;
    }
    residentBlocks = trackingBlocks < binningBlocks ? trackingBlocks : binningBlocks;
    return 0;
}



inline int configureTrackingWorkGrid(DeviceState* s)
{
    int residentBlocks = 0;
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor
    (
        &residentBlocks,
        s->particleTrackingKernel,
        s->particleBlockThreads,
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
    const int capacityGrid = s->particleCapacity/s->particleBlockThreads
        + (s->particleCapacity % s->particleBlockThreads != 0);
    const int saturationGrid = s->multiprocessorCount*residentBlocks;
    s->trackingWorkGrid = capacityGrid < saturationGrid
        ? capacityGrid : saturationGrid;
    std::fprintf(stderr,
        "Tracking geometry: B2=%d blocksPerSM=%d grid=%d\n",
        s->particleBlockThreads, residentBlocks, s->trackingWorkGrid);
    return 0;
}



inline cudaError_t launchParticleTracking(DeviceState* s, GPU_OPERATOR_TIME dt)
{
    const auto stream=ugkp::gpu::particleRecordingStream(s);
    const auto admission=preparePackingReception<true>(s,dt,stream);
    if (admission!=cudaSuccess) return admission;
    void* args[] = {&s->deviceState, &dt};
    return cudaLaunchKernel(s->particleTrackingKernel,
        dim3(s->trackingWorkGrid),dim3(s->particleBlockThreads),args,0,stream);
}

#pragma once
#include "GpuParticleExecutionContext.H"

inline int configureMobilePackingGrid(DeviceState* s)
{
    s->mobilePackingCooperativeGrid = 0;
    if (!s->jammingPressureEnabled) return 0;
    int device = 0, cooperative = 0, resident = 0;
    auto error = cudaGetDevice(&device);
    if (error == cudaSuccess)
        error = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device);
    if (error == cudaSuccess && cooperative)
        error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,
            completeMobilePackingProjectionCooperativeKernel, s->reductionBlockThreads, 0);
    if (error != cudaSuccess || resident <= 0)
    {
        if (error != cudaSuccess) setLastError("CUDA mobile-packing cooperative occupancy", error);
        else setLastErrorText("GPU does not support mobile-packing cooperative launch");
        return 1;
    }
    s->mobilePackingCooperativeGrid = s->multiprocessorCount*resident;
    return 0;
}

int applyMobilePackingProjection
(
    DeviceState* s,
    const GasHostPolicy::Time dt,
    const int block
)
{
    if (!s->jammingPressureEnabled || s->particleWorkGrid <= 0)
    {
        return 0;
    }

    if (dt == static_cast<GasHostPolicy::Weight>(0.0)) return 0;
    const int cellGrid = (s->nCells + block - 1)/block;
    cudaError_t err = cudaSuccess;

#define PACKING_LAUNCH(CALL, NAME) \
    CALL; \
    err = cudaGetLastError(); \
    if (err != cudaSuccess) \
    { \
        setLastError(NAME, err); \
        return 1; \
    }

    PACKING_LAUNCH
    (
        (clearMobilePackingMomentsKernel<<<std::max(cellGrid,s->particleWorkGrid), block,0,ugkp::gpu::particleRecordingStream(s)>>>(s->deviceState)),
        "clear mobile packing moments launch"
    );
    PACKING_LAUNCH
    (
        (accumulateMobilePackingMomentsKernel<<<s->particleWorkGrid, s->particleBlockThreads,0,ugkp::gpu::particleRecordingStream(s)>>>
        (s->deviceState, dt, s->csrCellLocalPathEnabled ? nullptr : s->packingCellCount)),
        "accumulate mobile packing moments launch"
    );
    if constexpr (splitPackingFlightPreview)
    {
        PACKING_LAUNCH
        (
            (resolveMobilePackingFlights<<<s->particleWorkGrid, s->particleBlockThreads,0,ugkp::gpu::particleRecordingStream(s)>>>
            (s->deviceState, dt)),
            "resolve mobile packing flights launch"
        );
    }
    PACKING_LAUNCH
    (
        (prepareMobilePackingProjectionKernel<<<cellGrid, block,0,ugkp::gpu::particleRecordingStream(s)>>>
        (s->deviceState, dt)),
        "prepare mobile packing projection launch"
    );

    if (s->mobilePackingCooperativeGrid <= 0)
    {
        setLastErrorText("mobile packing cooperative grid is unavailable");
        return 1;
    }
    GasHostPolicy::Time kernelDt = dt;
    // Capture the directory selected for this pre-transport graph branch.
    // Initial/rebuilt steps can use full bins even when other steps use split bins.
#if GPU_DIRECTORY_HAS_BASE_ONLY
    const bool split = s->useSplitPreDirectory != 0;
#else
    const bool split = s->splitPreDirectoryActive != 0;
#endif
    auto directory = !s->csrCellLocalPathEnabled ? PackingKickDirectory::scan
        : split ? PackingKickDirectory::split : PackingKickDirectory::full;
    void* cooperativeArguments[] = {&s->deviceState, &kernelDt, &directory};
    err = cudaLaunchCooperativeKernel
    (
        reinterpret_cast<const void*>
        (completeMobilePackingProjectionCooperativeKernel),
        dim3(s->mobilePackingCooperativeGrid),
        dim3(s->reductionBlockThreads),
        cooperativeArguments,
        0,
        ugkp::gpu::particleRecordingStream(s)
    );
    if (err != cudaSuccess)
    {
        setLastError("complete mobile packing projection launch", err);
        return 1;
    }
#undef PACKING_LAUNCH
    return 0;
}

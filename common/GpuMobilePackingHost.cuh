#pragma once
#include "GpuParticleExecutionContext.H"

constexpr int packingBedThreads=256;

inline int particleFlightThreads(const DeviceState* s)
{
    return splitPackingFlightPreview && s->jammingPressureEnabled
        ? std::min(32,s->particleBlockThreads) : s->particleBlockThreads;
}
__global__ void resolvePackingReceivers(DeviceState*);
template<bool Pressure> __global__ void solvePackingBedKernel(DeviceState*,GpuTime);

template<class K>
inline int packingResidentGrid(K kernel,int threads,int& blocks)
{
    ugkp::gpu::KernelResources resources;
    const auto e=ugkp::gpu::kernelResources(kernel,threads,0,resources);
    const int resident=resources.blocksPerMultiprocessor;
    if (e!=cudaSuccess || resident<=0)
    {
        if(e!=cudaSuccess) setLastError("CUDA packing cooperative occupancy",e);
        else setLastErrorText("zero occupancy in packing cooperative kernel");
        return 1;
    }
    blocks=resources.multiprocessors*resident;
    return 0;
}

inline int configureMobilePackingGrid(DeviceState* s)
{
    s->mobilePackingCooperativeGrid = 0;
    if (!s->jammingPressureEnabled) return 0;
    int device = 0, cooperative = 0;
    auto error = cudaGetDevice(&device);
    if (error == cudaSuccess)
        error = cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device);
    if (error != cudaSuccess || !cooperative)
    {
        if(error!=cudaSuccess) setLastError("CUDA packing cooperative launch support",error);
        else setLastErrorText("GPU does not support mobile-packing cooperative launch");
        return 1;
    }
    return packingResidentGrid(completeMobilePackingProjectionCooperativeKernel,
               s->reductionBlockThreads,s->mobilePackingCooperativeGrid)
        || packingResidentGrid(solvePackingBedKernel<false>,packingBedThreads,s->reception.bedGrid[0])
        || packingResidentGrid(solvePackingBedKernel<true>,packingBedThreads,s->reception.bedGrid[1])
        || packingResidentGrid(resolvePackingReceivers,ugkp::PackingReception::selectBins,s->reception.resolveGrid);
}

inline int beginMobilePackingPass(DeviceState* s,GasHostPolicy::Time dt,int block,cudaStream_t stream)
{
    if (!s->jammingPressureEnabled || s->particleWorkGrid<=0 || dt==0) return 0;
    const int grid=std::max((s->nCells+block-1)/block,s->particleWorkGrid);
    clearMobilePackingMomentsKernel<<<grid,block,0,stream>>>(s->deviceState);
    const auto err=cudaGetLastError();
    if (err!=cudaSuccess) {setLastError("clear mobile packing moments launch",err);return 1;}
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

    if constexpr (!splitPackingFlightPreview)
    {
        if (beginMobilePackingPass(s,dt,block,ugkp::gpu::particleRecordingStream(s))) return 1;
        PACKING_LAUNCH
        (
            (accumulateMobilePackingMomentsKernel<<<s->particleWorkGrid,s->particleBlockThreads,0,ugkp::gpu::particleRecordingStream(s)>>>
            (s->deviceState,dt)),
            "accumulate mobile packing moments launch"
        );
    }
    else
    {
        PACKING_LAUNCH
        (
            (resolveMobilePackingFlights<<<s->trackingWorkGrid, particleFlightThreads(s),0,ugkp::gpu::particleRecordingStream(s)>>>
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

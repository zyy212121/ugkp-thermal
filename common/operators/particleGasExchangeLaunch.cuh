#pragma once

template<class... Values>
inline cudaError_t launchParticleKernel
(
    const void* kernel, const dim3 grid, const dim3 block, cudaStream_t stream, Values... values
)
{
    void* arguments[] = {static_cast<void*>(&values)...};
    return cudaLaunchKernel(kernel, grid, block, arguments, 0, stream);
}

template<class Seen,class DragModel>
inline void bindParticleExchangeModel(DeviceState* s)
{
    s->exchangeKernels.accumulate=reinterpret_cast<const void*>(
        accumulateParticleGasExchangeKernel<DragModel,Seen>);
    s->exchangeKernels.advance=reinterpret_cast<const void*>(
        relaxMobileParticlesToResidentGasKernelStatic<DragModel,Seen::wallScan>);
}

template<class Seen>
inline void bindParticleGasExchange(DeviceState* s)
{
    if (s->dragModelId==ugkp::exchange::gidaspow)
        bindParticleExchangeModel<Seen,ugkwpGpuDrag::GidaspowErgunWenYuDrag>(s);
    else
        bindParticleExchangeModel<Seen,ugkwpGpuDrag::SchillerNaumannDrag>(s);
}

struct ParticleWallProfileLaunch
{
    cudaGraphNode_t pending=nullptr;

    cudaError_t submit(DeviceState* s,int grid,int block,cudaStream_t stream)
    {
        const auto kernel=s->particleDynamics.faces;
        if (stream)
        {
            cudaStreamCaptureStatus status;
            cudaGraph_t graph=nullptr;
            const cudaGraphNode_t* dependencies=nullptr;
            size_t count=0;
#if CUDART_VERSION >= 13000
            auto err=cudaStreamGetCaptureInfo(stream,&status,nullptr,&graph,&dependencies,nullptr,&count);
#else
            auto err=cudaStreamGetCaptureInfo_v2(stream,&status,nullptr,&graph,&dependencies,&count);
#endif
            if (err!=cudaSuccess) return err;
            if (status==cudaStreamCaptureStatusActive)
            {
                void* args[]={&s->deviceState};
                cudaKernelNodeParams params{};
                params.func=const_cast<void*>(kernel);
                params.gridDim=dim3(grid);
                params.blockDim=dim3(block);
                params.kernelParams=args;
                return cudaGraphAddKernelNode(&pending,graph,dependencies,count,&params);
            }
        }
        return launchParticleKernel(kernel,grid,block,stream,s->deviceState);
    }

    int join(cudaStream_t stream)
    {
        if (!pending) return 0;
#if CUDART_VERSION >= 13000
        const auto err=cudaStreamUpdateCaptureDependencies(stream,&pending,nullptr,1,cudaStreamAddCaptureDependencies);
#else
        const auto err=cudaStreamUpdateCaptureDependencies(stream,&pending,1,cudaStreamAddCaptureDependencies);
#endif
        if (err==cudaSuccess) return 0;
        setLastError("particle wall profile dependency",err);
        return 1;
    }
};

inline int prepareParticleGasExchange(DeviceState* s,int grid,int block,cudaStream_t stream,
    ParticleWallProfileLaunch& wall)
{
    cudaError_t err;
    const auto faces=s->particleDynamics.faces;
    const int boundaryFaces=s->nFaces-s->nInternalFaces;
    if (faces && boundaryFaces>0)
    {
        const int threads=s->fixedFaceBlockThreads;
        err=wall.submit(s,(boundaryFaces+threads-1)/threads,threads,stream);
        if (err!=cudaSuccess) {setLastError("publish particle near-wall face profile",err);return 1;}
    }
    computePressureGradientKernel<<<grid, block,0,stream>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("computePressureGradientKernel pre-coupling launch", err);
        return 1;
    }

    int planeLog=-1;
    int tiles=grid;
    if (particleFluxFlight(*s) && s->nCells>0)
    {
        planeLog=0;
        while ((std::size_t(s->nCells)<<planeLog)<std::size_t(s->nCellPlanes)
            && (1<<planeLog)<block) ++planeLog;
        tiles=int(((std::size_t(s->nCells)<<planeLog)+block-1)/block);
    }
    if (faces) snapshotParticleGasCouplingStateKernel<true><<<tiles,block,0,stream>>>(s->deviceState,planeLog);
    else snapshotParticleGasCouplingStateKernel<false><<<tiles,block,0,stream>>>(s->deviceState,planeLog);
    err=cudaGetLastError();
    if (err!=cudaSuccess) {setLastError("particle coupling snapshot",err);return 1;}
    err=cudaMemsetAsync(s->particleExchangeEnergy,0,s->nCells*sizeof(GpuEnergy),stream);
    if(err!=cudaSuccess){setLastError("clear particle energy",err);return 1;}
    return 0;
}

template<class DragModel>
inline int launchParticleExchangeModel(DeviceState* s,int grid,int block,int particleGrid,
    cudaStream_t stream,GpuTime dt,DragModel model)
{
    if constexpr (splitPackingFlightPreview)
        if (beginMobilePackingPass(s,dt,block,stream)) return 1;
    const auto& kernels=s->exchangeKernels;
    auto err=cudaMemsetAsync(s->particleExchange,0,
        ugkp::exchange::stride*std::size_t(s->nCells)*sizeof(GpuReal),stream);
    if (err!=cudaSuccess) {setLastError("clear particle exchange",err);return 1;}
    err=launchParticleKernel(kernels.accumulate,particleStreamingBlocks(s,particleGrid),s->particleBlockThreads,
        stream,s->deviceState,dt,model);
    if (err!=cudaSuccess) {setLastError("accumulate particle exchange",err);return 1;}
    applyParticleGasExchangeKernel<<<grid,block,0,stream>>>(s->deviceState);
    err=cudaGetLastError();
    if (err!=cudaSuccess) {setLastError("implicit particle exchange",err);return 1;}
    const int work=splitPackingFlightPreview && s->jammingPressureEnabled
        ? particleStreamingBlocks(s,particleGrid)
        : particleGrid;
    err=launchParticleKernel(kernels.advance,work,s->particleBlockThreads,
        stream,s->deviceState,dt,model);
    if (err!=cudaSuccess) {setLastError("advance mobile exchange",err);return 1;}
    settleParticleGasExchangeEnergyKernel<<<grid,block,0,stream>>>(s->deviceState);
    err=cudaGetLastError();
    if (err!=cudaSuccess) {setLastError("settle particle exchange",err);return 1;}
    return 0;
}

inline int launchParticleGasExchange(DeviceState* s,int grid,int block,int particleGrid,
    cudaStream_t stream,GpuTime dt)
{
    if (s->dragModelId==ugkp::exchange::gidaspow)
        return launchParticleExchangeModel(s,grid,block,particleGrid,stream,dt,
            ugkwpGpuDrag::GidaspowErgunWenYuDrag{s->dragResidualRe});
    return launchParticleExchangeModel(s,grid,block,particleGrid,stream,dt,
        ugkwpGpuDrag::SchillerNaumannDrag{});
}

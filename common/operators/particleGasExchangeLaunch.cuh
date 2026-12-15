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
        relaxMobileParticlesToResidentGasKernelStatic<DragModel,Seen::wallScan,Seen::dispersion>);
}

template<class Seen>
inline void bindParticleGasExchange(DeviceState* s)
{
    if (s->dragModelId==ugkp::exchange::gidaspow)
        bindParticleExchangeModel<Seen,ugkwpGpuDrag::GidaspowErgunWenYuDrag>(s);
    else
        bindParticleExchangeModel<Seen,ugkwpGpuDrag::SchillerNaumannDrag>(s);
}

inline int prepareParticleGasExchange(DeviceState* s,int grid,int block,cudaStream_t stream)
{
    cudaError_t err;
    const auto faces=s->particleDynamics.faces;
    const int boundaryFaces=s->nFaces-s->nInternalFaces;
    if (faces && boundaryFaces>0)
    {
        const int threads=s->fixedFaceBlockThreads;
        err=launchParticleKernel(faces,(boundaryFaces+threads-1)/threads,threads,stream,s->deviceState);
        if (err!=cudaSuccess) {setLastError("publish particle near-wall face profile",err);return 1;}
    }
    computePressureGradientKernel<<<grid, block,0,stream>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("computePressureGradientKernel pre-coupling launch", err);
        return 1;
    }

    if (faces) snapshotParticleGasCouplingStateKernel<true><<<grid,block,0,stream>>>(s->deviceState);
    else snapshotParticleGasCouplingStateKernel<false><<<grid,block,0,stream>>>(s->deviceState);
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
    const auto& kernels=s->exchangeKernels;
    auto err=cudaMemsetAsync(s->particleExchange,0,
        ugkp::exchange::stride*std::size_t(s->nCells)*sizeof(GpuReal),stream);
    if (err!=cudaSuccess) {setLastError("clear particle exchange",err);return 1;}
    err=launchParticleKernel(kernels.accumulate,particleGrid,s->particleBlockThreads,
        stream,s->deviceState,dt,model);
    if (err!=cudaSuccess) {setLastError("accumulate particle exchange",err);return 1;}
    applyParticleGasExchangeKernel<<<grid,block,0,stream>>>(s->deviceState);
    err=cudaGetLastError();
    if (err!=cudaSuccess) {setLastError("implicit particle exchange",err);return 1;}
    err=launchParticleKernel(kernels.advance,particleGrid,s->particleBlockThreads,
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

#pragma once
#include "ParticleResidentInterval.H"

template<class DragModel, bool Cached = false>
__global__ void relaxMobileParticlesToResidentGasKernelStatic
(
    DeviceState* sp,
    const GPU_OPERATOR_TIME requestedDt,
    const DragModel dragModel
)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    DeviceState& s = *sp;
    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    const PackingMomentPass pass(s,nParticles,dt);
    const int last=nParticles>0 ? (nParticles-1)/int(blockDim.x) : -1;
    const int begin=(last-int(blockIdx.x))*int(blockDim.x)+int(threadIdx.x);
    for (int i=begin;i>=0;i-=int(gridDim.x*blockDim.x))
    {
        if (i>=nParticles) continue;
        if
        (
            s.pStatus[i] != 0
         && exchangeParticleMobile(s,i)
        )
        {
            ParticleFlightVector sum{};
            double3 from{};
            if (particleFluxFlight(s) || (splitPackingFlightPreview && pass.compact))
                from={__ldcs(s.px+i),__ldcs(s.py+i),__ldcs(s.pz+i)};
            relaxOneParticleToResidentGas<true, DragModel, Cached>(s,i,dt,dragModel,sum,from);
            if constexpr (splitPackingFlightPreview)
                if (s.jammingPressureEnabled && requestedDt!=0) pass.add(s,i,dt,&sum,&from);
        }
    }
}

#if GPU_OPERATOR_THERMAL
template<class DragModel>
__global__ void relaxWallBoundParticlesToResidentGasKernelStatic
(
    DeviceState* sp,
    const GPU_OPERATOR_TIME requestedDt,
    const DragModel dragModel
)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    DeviceState& s = *sp;
    const int nWallBound = Foam::gpuWall::wallBoundDirectoryCount(s);
    const int count=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    const PackingMomentPass pass(s,count,dt);
    for
    (
        int entry = blockIdx.x*blockDim.x + threadIdx.x;
        entry < nWallBound;
        entry += blockDim.x*gridDim.x
    )
    {
        const int i = Foam::gpuWall::wallBoundDirectoryParticle(s, entry);
        if (i < 0 || i >= s.particleCapacity)
        {
            asm("trap;");
        }
        if
        (
            s.pStatus[i] != 0
         && s.pStuck[i] != Foam::gpuThermal::particleWallMobile
        )
        {
            ParticleFlightVector sum{};
            relaxOneParticleToResidentGas<false>(s, i, dt, dragModel, sum);
            if constexpr (splitPackingFlightPreview)
                if (s.jammingPressureEnabled && requestedDt!=0 && i<count) pass.add(s,i,dt);
        }
    }
}
#endif

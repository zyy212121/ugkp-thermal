#pragma once
#include "../wall/ParticleSeenGas.cuh"
#include "../wall/ParticleWallPlaneIndices.cuh"
#include <cstddef>
#include <cmath>

struct ExchangeResponse
{
    GpuReal drag, lambda, dx, dy, dz, ex, ey, ez, decay, heat, temperature, seenT;
    bool wallDrag=false;

    __device__ bool useFluxDrift(GpuReal scale) const
    {
        return !wallDrag && lambda>0 && drag>0 && scale>0;
    }
};

struct MobileExchangeView
{
    enum Field { lambda, signedDrag, heat, seenT, fields };
    static_assert(int(fields)==ParticleGasDynamicsState::exchangeFields);
    GpuReal* dx;
    GpuReal* dy;
    GpuReal* dz;
    GpuReal* slot;
    std::size_t stride;

    __device__ void store(const ExchangeResponse& p, const DeviceState& s, int c) const
    {
        slot[lambda*stride]=p.lambda;
        *dx=p.dx;
        *dy=p.dy;
        *dz=p.dz;
        slot[heat*stride]=p.heat;
        if (s.particleDynamics.wallPlanes[c].x!=noParticleWallPlane)
        {
            slot[signedDrag*stride]=p.wallDrag ? -p.drag : p.drag;
            slot[seenT*stride]=p.seenT;
        }
    }

    __device__ void load(ExchangeResponse& p, const DeviceState& s, int c) const
    {
        p.lambda=__ldcs(slot+lambda*stride);
        p.dx=__ldcs(dx);
        p.dy=__ldcs(dy);
        p.dz=__ldcs(dz);
        p.heat=__ldcs(slot+heat*stride);
        if (s.particleDynamics.wallPlanes[c].x!=noParticleWallPlane)
        {
            const GpuReal stored=__ldcs(slot+signedDrag*stride);
            p.wallDrag=::signbit(stored);
            p.drag=::fabs(stored);
            p.seenT=__ldcs(slot+seenT*stride);
        }
        else
        {
            p.wallDrag=false;
            p.drag=p.lambda;
            p.seenT=particleCouplingGas(s,c).T;
        }
        p.decay=p.drag*(GpuReal(2)-p.drag);
    }
};

__device__ __forceinline__ MobileExchangeView mobileExchangeView(const DeviceState& s,int i)
{
    return {s.puxOld+i,s.puyOld+i,s.puzOld+i,s.particleDynamics.exchangeScratch+i,std::size_t(s.particleCapacity)};
}

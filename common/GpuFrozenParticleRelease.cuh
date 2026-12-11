#pragma once
#include "wall/GpuColdWall1DHandles.cuh"
#include "wall/GpuFiniteWallContact.H"
#include "GpuParticleCaloric.H"



template<class Real>
__device__ Real frozenReleaseKineticHeat(Real x,Real y,Real z)
{
    const Real k=Real(Foam::gpuThermal::frozenContactReleaseFraction);
    return Real(.5)*(Real(1)-k*k)*(x*x+y*y+z*z);
}
template<class State>
__device__ GpuReal frozenReleaseNodeEnthalpy(const State& s,int i)
{
    GpuReal h=0.f;
    for(int n=0;n<8;++n)
        h+=GpuReal(s.pColdNodeSpecificEnthalpy[Foam::gpuWall::coldWallSlot(s,i)*8+n])/8;
    return h;
}
template<class State>
__device__ void publishFrozenReleaseEnergy(State& s,int i,GpuReal h)
{
    const ugkwp::ParticleCaloric freeLaw;
    s.pT[i]=freeLaw.temperature(h);
    if constexpr(sizeof(GpuReal)==sizeof(float))
        s.pThermalEnthalpyResidual[i]+=h-freeLaw.enthalpy(s.pT[i]);
}

#include "wall/GpuColdWallEnthalpyDatum.cuh"

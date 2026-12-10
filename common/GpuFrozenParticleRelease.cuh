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
__device__ GpuReal frozenReleaseNodeEnthalpy(const State& s,int i,int nodes)
{
    GpuReal h=0.f;
    for(int n=0;n<nodes;++n)
        h+=(nodes==8?GpuReal(s.pColdNodeSpecificEnthalpy[Foam::gpuWall::coldWallSlot(s,i)*8+n])
                    :GpuReal(s.pCold2DNodeSpecificEnthalpy[i*64+n]))/nodes;
    return h;
}
template<class State>
__device__ void publishFrozenReleaseEnergy(State& s,int i,GpuReal h,bool cold1D=false)
{
    (void)cold1D;
    const ugkwp::ParticleCaloric freeLaw;
    s.pT[i]=freeLaw.temperature(h);
}

#include "wall/GpuColdWallEnthalpyDatum.cuh"

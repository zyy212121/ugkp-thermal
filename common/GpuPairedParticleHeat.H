#pragma once
#include "GpuPrecisionTypes.H"
#include "operators/ParticleExchangeHeat.H"

#if defined(__CUDACC__)
#define UGKWP_PAIRED_HEAT_HD __host__ __device__
#else
#define UGKWP_PAIRED_HEAT_HD
#endif

namespace ugkwp {
UGKWP_PAIRED_HEAT_HD inline GpuReal pairedHeatBathFraction(
    GpuReal a, GpuReal capacity, GpuReal gasCapacity)
{
    if (!(a>0 && capacity>0 && gasCapacity>0)) return 1;
    if (a>1) a=1;
    // Avoid overflow in the sum of disparate heat capacities.
    const GpuReal invR=gasCapacity>=capacity
        ? GpuReal(1)/(GpuReal(1)+capacity/gasCapacity)
        : (gasCapacity/capacity)/(GpuReal(1)+gasCapacity/capacity);
    if (a==1 || invR==0) return invR;
    const GpuReal d=-std::log1p(-a), x=d/invR;
    const GpuReal beta=x<GPU_R(1e-5)
        ? (GpuReal(1)-x*GpuReal(.5)+x*x/GpuReal(6))*(d/a)
        : (invR/a)*thermalRelaxationFraction(x);
    return beta<0 ? 0 : (beta>1 ? 1 : beta);
}

UGKWP_PAIRED_HEAT_HD inline GpuReal pairedHeatBath(
    GpuReal A,GpuReal B,GpuReal C,GpuReal gasCapacity,GpuReal gasTemperature)
{
    if (!(A>0 && C>0)) return gasTemperature;
    const GpuReal mean=B/A, beta=pairedHeatBathFraction(A/C,C,gasCapacity);
    return mean+beta*(gasTemperature-mean);
}

UGKWP_PAIRED_HEAT_HD inline GpuReal pairedHeatAcceptanceScale(
    GpuReal proposed, GpuReal available)
{
    if (!(proposed>0)) return 1;
    if (!(available>0)) return 0;
    return proposed>available ? available/proposed : 1;
}

template<class Caloric>
UGKWP_PAIRED_HEAT_HD inline GpuReal boundedParticleSpecificHeat(
    const Caloric& law,GpuReal oldH,GpuReal Ti,GpuReal Tg,GpuReal,
    GpuReal a,GpuReal Tmin,GpuReal Tmax)
{
    if (!(a>0) || Ti==Tg) return 0;
    if (a>1) a=1;
    GpuReal next=Ti+a*(Tg-Ti);
    next=next<Tmin ? Tmin : (next>Tmax ? Tmax : next);
    return law.enthalpy(next)-oldH;
}
}
#undef UGKWP_PAIRED_HEAT_HD

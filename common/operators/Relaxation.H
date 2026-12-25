#pragma once
#include <cmath>
#if defined(__CUDACC__)
#define UGKP_RELAX_HD __host__ __device__
#else
#define UGKP_RELAX_HD
#endif

namespace ugkwp {
template<class Real>
UGKP_RELAX_HD inline Real relaxationFraction(Real exposure)
{
    return -std::expm1(-exposure);
}

template<class Real>
UGKP_RELAX_HD inline Real capacityShare(Real own, Real other)
{
    if (own>=other) return Real(1)/(Real(1)+other/own);
    const Real ratio=own/other;
    return ratio/(Real(1)+ratio);
}

template<class Real>
UGKP_RELAX_HD inline Real finiteCapacityHeatExchange(
    Real gasCapacity, Real solidCapacity, Real temperatureGap, Real solidExposure)
{
    if (!(gasCapacity>0 && solidCapacity>0 && solidExposure>0)) return Real(0);
    const Real share=capacityShare(gasCapacity,solidCapacity);
    const Real capacity=gasCapacity>=solidCapacity
        ? solidCapacity*share : gasCapacity/(Real(1)+gasCapacity/solidCapacity);
    const Real accepted=share>0 ? relaxationFraction(solidExposure/share) : Real(1);
    return capacity*accepted*temperatureGap;
}
}
#undef UGKP_RELAX_HD

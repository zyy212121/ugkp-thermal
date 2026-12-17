#pragma once
#include <cmath>

#ifdef __CUDACC__
#define UGKP_RECOIL_HD __host__ __device__
#else
#define UGKP_RECOIL_HD
#endif

namespace Foam { namespace gpuThermal {

template<class Time, class Real>
UGKP_RECOIL_HD inline Time coldWallRecoilDuration
(
    const Time radialTime, const Time capillaryTime, const Real maximumSpread
) noexcept
{
    const Time inverseSpread = Time(1)/std::fmax(Time(maximumSpread), Time(1));
    const Time thicknessToRadius = Time(4.0/3.0)*inverseSpread*inverseSpread*inverseSpread;
    return std::hypot(radialTime, capillaryTime*thicknessToRadius);
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallRecoilArea
(
    const Real phase, const Real maximumArea, const Real diameter
) noexcept
{
    if (!(phase > Real(0))) return Real(1);
    if (phase >= Real(1)) return Real(0);
    constexpr Real pi = Real(3.14159265358979323846);
    const Real spreadSquared = std::fmax(maximumArea/(Real(0.25)*pi*diameter*diameter), Real(1));
    const Real scaledSpread = Real(3.0/64.0)*pi*spreadSquared;
    const Real axialWeight = Real(1)/std::fma(scaledSpread*scaledSpread, spreadSquared, Real(1));
    const Real u = std::fmax(std::cos((pi/Real(2))*phase), Real(0));
    return u*std::fma(Real(1) - axialWeight, u, axialWeight);
}

} }

#undef UGKP_RECOIL_HD

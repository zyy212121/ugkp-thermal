#pragma once
#include <cmath>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace coldWallValidation {
struct Controls {
    float sigmaScale, muScale;
    enum Law { original, axial, coupled } law;
};
static Controls host{1.f, 1.f, Controls::coupled};
#ifdef __CUDACC__
static __device__ __constant__ Controls device;
static __host__ inline bool loadControls() {
    const char* mode = std::getenv("UGKP_DROP_RECOIL");
    const char* sigma = std::getenv("UGKP_DROP_SIGMA_SCALE");
    const char* mu = std::getenv("UGKP_DROP_MU_SCALE");
    if (!mode || !sigma || !mu) return false;
    auto law = Controls::coupled;
    if (!std::strcmp(mode, "before")) law = Controls::original;
    else if (!std::strcmp(mode, "axial")) law = Controls::axial;
    else if (std::strcmp(mode, "after")) return false;
    char* sigmaEnd;
    char* muEnd;
    host = {std::strtof(sigma,&sigmaEnd),std::strtof(mu,&muEnd),law};
    if (*sigmaEnd || *muEnd || !(host.sigmaScale>0) || !(host.muScale>0)
        || !std::isfinite(host.sigmaScale) || !std::isfinite(host.muScale)) return false;
    return cudaMemcpyToSymbol(device,&host,sizeof(host))==cudaSuccess;
}
#define CW_HD __host__ __device__
#else
#define CW_HD
#endif
static CW_HD inline const Controls& data() {
#ifdef __CUDA_ARCH__
    return device;
#else
    return host;
#endif
}
template<class Time, class Real>
CW_HD inline Time axialFloorDuration
(
    const Time radialTime, const Time capillaryTime, const Real maximumSpread
) noexcept
{
    const Time inverseSpread = Time(1)/std::fmax(Time(maximumSpread), Time(1));
    const Time thicknessToRadius = Time(4.0/3.0)*inverseSpread*inverseSpread*inverseSpread;
    return std::hypot(radialTime, capillaryTime*thicknessToRadius);
}

template<class Real>
CW_HD inline Real axialFloorArea
(
    const Real cosine, const Real maximumArea, const Real diameter
) noexcept
{
    constexpr Real pi = Real(3.1415926535897932384626433832795);
    const Real spreadSquared = std::fmax(maximumArea/(Real(0.25)*pi*diameter*diameter), Real(1));
    const Real scaledSpread = Real(3.0/64.0)*pi*spreadSquared;
    const Real axialWeight = Real(1)/std::fma(scaledSpread*scaledSpread, spreadSquared, Real(1));
    const Real u = std::fmax(cosine, Real(0));
    return u*std::fma(Real(1)-axialWeight, u, axialWeight);
}

#undef CW_HD
}

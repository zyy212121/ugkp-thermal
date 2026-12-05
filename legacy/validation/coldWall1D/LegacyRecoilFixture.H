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
    enum Law { original, coupled } law;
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
#undef CW_HD
}

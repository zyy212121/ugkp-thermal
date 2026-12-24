#include "../GpuPrecisionTypes.H"
#include "../operators/Relaxation.H"
#ifndef GPU_COUPLING_MATH_H
#define GPU_COUPLING_MATH_H

#include <cmath>

#if defined(__CUDACC__)
#define GPU_COUPLING_HD __host__ __device__
#else
#define GPU_COUPLING_HD
#endif

GPU_COUPLING_HD inline GpuEnergy gpuFiniteCapacityHeatExchange
(
    const GpuEnergy gasCapacity,
    const GpuEnergy solidCapacity,
    const GpuEnergy gasTemperature,
    const GpuEnergy solidTemperature,
    const GpuEnergy solidRelaxationRate,
    const GpuTime dt
)
{
    if (!(solidRelaxationRate>0 && dt>0)) return GpuEnergy(0);
    return ugkwp::finiteCapacityHeatExchange(gasCapacity,solidCapacity,
        gasTemperature-solidTemperature,solidRelaxationRate*GpuEnergy(dt));
}

#undef GPU_COUPLING_HD

#endif

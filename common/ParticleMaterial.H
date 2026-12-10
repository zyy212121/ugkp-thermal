#pragma once
#include "GpuPrecisionTypes.H"
#include "GpuParticleCaloric.H"

namespace ugkwp
{
struct ParticleMaterial
{
    GpuReal density;
    ParticleCaloric caloric{};
#if defined(__CUDACC__)
    __host__ __device__
#endif
    GpuReal sphereMass(GpuReal diameter) const
    {
        return density*GPU_R(0.52359877559829887308)*diameter*diameter*diameter;
    }
};
}

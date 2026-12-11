#include "GpuPrecisionTypes.H"
#ifndef GPU_THERMAL_GPU_PARTICLE_WALL_CONTACT_HEAT_H
#define GPU_THERMAL_GPU_PARTICLE_WALL_CONTACT_HEAT_H

#include "GpuAluminaProperties.H"
#include "GpuWallInterfaceHeat.H"
#include "../GpuParticleCaloric.H"

#include <cmath>
#include <limits>
#include <cfloat>

#if defined(__CUDACC__)
#define GPU_PARTICLE_WALL_CONTACT_HD __host__ __device__
#else
#define GPU_PARTICLE_WALL_CONTACT_HD
#endif

namespace Foam
{
namespace gpuThermal
{

GPU_PARTICLE_WALL_CONTACT_HD inline GpuReal representedDepositionContactArea
(
    const GpuReal parcelReferenceDensityKgM3,
    const GpuReal diameterM,
    const GpuReal depositionAreaM2,
    const GpuReal parcelMassKg
) noexcept
{
    const GpuReal physicalParticleMassKg =
        ugkwp::ParticleMaterial{parcelReferenceDensityKgM3}.sphereMass(diameterM);
    const GpuReal representedAreaM2 =
        depositionAreaM2*parcelMassKg/physicalParticleMassKg;
    return representedAreaM2;
}

}
}

#undef GPU_PARTICLE_WALL_CONTACT_HD

#endif


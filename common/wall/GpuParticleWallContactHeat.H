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
constexpr GpuReal particleWallContactNormalSpeedFloorMps = GPU_R(1.0e-12);

struct ParticleWallContactResult
{
    bool valid;
    GpuReal particleTemperatureK;
    GpuReal particleEnergyChangeJ;
    GpuReal wallEnergyJ;
    GpuReal fraction;
    GpuReal strength;
    GpuReal physicalParticleMassKg;
    GpuReal weber;
    GpuReal ohnesorge;
    GpuReal xiMax;
    GpuTime contactDurationS;
    GpuReal integratedContactAreaM2S;
    GpuReal depositionAreaM2;
};

template<class Real>
GPU_PARTICLE_WALL_CONTACT_HD inline bool finiteParticleWallContactValue(const Real value) noexcept
{
    return value == value && value >= -std::numeric_limits<Real>::max()
        && value <= std::numeric_limits<Real>::max();
}

GPU_PARTICLE_WALL_CONTACT_HD inline ParticleWallContactResult
invalidParticleWallContactResult() noexcept
{
    return
    {
        false, GPU_R(0.0), GPU_R(0.0), GPU_R(0.0), GPU_R(0.0), GPU_R(0.0), GPU_R(0.0),
        GPU_R(0.0), GPU_R(0.0), GPU_R(0.0), GPU_R(0.0), GPU_R(0.0), GPU_R(0.0)
    };
}

GPU_PARTICLE_WALL_CONTACT_HD inline ParticleWallContactResult
lumpedParticleWallInterfaceContact
(
    const GpuReal particleTemperatureK,
    const GpuReal wallTemperatureK,
    const GpuReal physicalParticleMassKg,
    const GpuReal parcelMassKg,
    const GpuReal conductanceTimeIntegralJK
) noexcept
{
    if (conductanceTimeIntegralJK == GPU_R(0.0))
    {
        return
        {
            true,
            particleTemperatureK,
            GPU_R(0.0),
            GPU_R(0.0),
            GPU_R(0.0),
            GPU_R(0.0),
            physicalParticleMassKg,
            GPU_R(0.0),
            GPU_R(0.0),
            GPU_R(0.0),
            GPU_R(0.0),
            GPU_R(0.0),
            GPU_R(0.0)
        };
    }

    const ugkwp::ParticleCaloric caloric;
    const GpuReal oldSpecificEnthalpy =
        GpuReal(caloric.enthalpy(particleTemperatureK));
    GpuReal lower = particleTemperatureK < wallTemperatureK
      ? particleTemperatureK
      : wallTemperatureK;
    GpuReal upper = particleTemperatureK > wallTemperatureK
      ? particleTemperatureK
      : wallTemperatureK;
    for (int iteration = 0; iteration < 48; ++iteration)
    {
        const GpuReal middle = GPU_R(0.5)*(lower + upper);
        const GpuReal residual =
            physicalParticleMassKg
           *(GpuReal(caloric.enthalpy(middle)) - oldSpecificEnthalpy)
          + conductanceTimeIntegralJK*(middle - wallTemperatureK);

        if (residual < GPU_R(0.0))
        {
            lower = middle;
        }
        else
        {
            upper = middle;
        }
    }
    const GpuReal newTemperatureK = GPU_R(0.5)*(lower + upper);
    const GpuReal physicalWallEnergyJ =
        physicalParticleMassKg
       *(
            oldSpecificEnthalpy
          - GpuReal(caloric.enthalpy(newTemperatureK))
        );
    const GpuReal parcelWallEnergyJ =
        physicalWallEnergyJ*parcelMassKg/physicalParticleMassKg;

    return
    {
        finiteParticleWallContactValue(newTemperatureK)
         && finiteParticleWallContactValue(physicalWallEnergyJ)
         && finiteParticleWallContactValue(parcelWallEnergyJ),
        newTemperatureK,
        -parcelWallEnergyJ,
        parcelWallEnergyJ,
        GPU_R(0.0),
        conductanceTimeIntegralJK,
        physicalParticleMassKg,
        GPU_R(0.0),
        GPU_R(0.0),
        GPU_R(0.0),
        GPU_R(0.0),
        conductanceTimeIntegralJK,
        GPU_R(0.0)
    };
}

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


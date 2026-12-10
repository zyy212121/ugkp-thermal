#include "GpuPrecisionTypes.H"
#include "ParticleMaterial.H"
#ifndef GPU_THERMAL_GPU_ALUMINA_PROPERTIES_H
#define GPU_THERMAL_GPU_ALUMINA_PROPERTIES_H

#include <cmath>
#include <limits>
#include <cfloat>

#if defined(__CUDACC__)
#define GPU_ALUMINA_HD __host__ __device__
#else
#define GPU_ALUMINA_HD
#endif

namespace Foam
{
namespace gpuThermal
{
constexpr GpuReal aluminaPropertyTemperatureMinK = ugkwp::ParticleCaloric::liquidMin;
constexpr GpuReal aluminaPropertyTemperatureMaxK = ugkwp::ParticleCaloric::liquidMax;
constexpr GpuReal aluminaMolarMassKgMol = GPU_R(0.101961276);
constexpr GpuReal aluminaThermalConductivityWmK = GPU_R(2.70);

constexpr GpuReal aluminaViscosityActivationK = GPU_R(9743.0);

struct AluminaLiquidProperties
{
    bool valid;
    GpuReal temperatureK;
    GpuReal densityKgM3;
    GpuReal viscosityPaS;
    GpuReal surfaceTensionNM;
    GpuReal specificHeatJkgK;
    GpuReal thermalConductivityWmK;
};

template<class Real>
GPU_ALUMINA_HD inline bool finiteAluminaValue(const Real value) noexcept
{
    return value == value && value >= -std::numeric_limits<Real>::max()
        && value <= std::numeric_limits<Real>::max();
}

template<class Real>
GPU_ALUMINA_HD inline Real clampAlumina
(
    const Real value,
    const Real lower,
    const Real upper
) noexcept
{
    return value < lower ? lower : (value > upper ? upper : value);
}

GPU_ALUMINA_HD inline GpuReal aluminaSpecificHeatJkgK(GpuReal temperatureK) noexcept
{
    return ugkwp::ParticleCaloric::liquidCp(temperatureK);
}

GPU_ALUMINA_HD inline GpuReal aluminaSurfaceEnergy(const GpuReal t) noexcept
{
    const GpuReal temperature=clampAlumina(t,aluminaPropertyTemperatureMinK,aluminaPropertyTemperatureMaxK);
    return GPU_R(0.632)-GPU_R(2.310e-5)*(temperature-aluminaPropertyTemperatureMinK);
}

GPU_ALUMINA_HD inline AluminaLiquidProperties liquidAluminaProperties
(
    const ugkwp::ParticleMaterial& particle, const GpuReal particleTemperatureK
) noexcept
{
    const GpuReal temperatureK = clampAlumina
    (
        particleTemperatureK,
        aluminaPropertyTemperatureMinK,
        aluminaPropertyTemperatureMaxK
    );
    const GpuReal densityKgM3 = particle.density;
    const GpuReal surfaceTensionNM = aluminaSurfaceEnergy(temperatureK);
    const GpuReal viscosityPaS =
        GPU_R(5.77e-4)*std::exp(aluminaViscosityActivationK/temperatureK);
    const GpuReal specificHeatJkgK = aluminaSpecificHeatJkgK(temperatureK);
    const GpuReal thermalConductivityWmK = aluminaThermalConductivityWmK;

    const bool valid =
        finiteAluminaValue(densityKgM3)
     && finiteAluminaValue(surfaceTensionNM)
     && finiteAluminaValue(viscosityPaS)
     && finiteAluminaValue(specificHeatJkgK)
     && densityKgM3 > GPU_R(0.0)
     && surfaceTensionNM > GPU_R(0.0)
     && viscosityPaS > GPU_R(0.0)
     && specificHeatJkgK > GPU_R(0.0)
     && thermalConductivityWmK > GPU_R(0.0);
    return
    {
        valid,
        temperatureK,
        densityKgM3,
        viscosityPaS,
        surfaceTensionNM,
        specificHeatJkgK,
        thermalConductivityWmK
    };
}

}                        
}                  

#undef GPU_ALUMINA_HD

#endif

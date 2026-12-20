#include "GpuPrecisionTypes.H"
#ifndef GPU_THERMAL_GPU_CAPILLARY_DETACHMENT_H
#define GPU_THERMAL_GPU_CAPILLARY_DETACHMENT_H

#include "GpuAluminaProperties.H"

#include <cmath>

#if defined(__CUDACC__)
#define GPU_CAPILLARY_HD __host__ __device__
#else
#define GPU_CAPILLARY_HD
#endif

namespace Foam
{
namespace gpuThermal
{
constexpr GpuReal capillaryPi =
    GPU_R(3.141592653589793238462643383279502884);

struct CapillaryDetachmentState
{
    bool valid;
    GpuReal adhesionSpecificEnergyJkg;
    GpuReal contactAngleCosine;
    GpuReal equilibriumContactAreaM2;
};

struct CapillaryContactDamageResult
{
    bool valid;
    bool detached;
    GpuReal remainingContactAreaM2;
    GpuReal consumedContactAreaM2;
    GpuReal residualSpecificEnergyJkg;
};

GPU_CAPILLARY_HD inline bool finiteCapillaryValue
(
    const GpuReal value
) noexcept
{
    return finiteAluminaValue(value);
}

GPU_CAPILLARY_HD inline GpuReal clampCapillary
(
    const GpuReal value,
    const GpuReal lower,
    const GpuReal upper
) noexcept
{
    return clampAlumina(value, lower, upper);
}

GPU_CAPILLARY_HD inline CapillaryDetachmentState
evaluateCapillaryDetachmentState
(
    const ugkwp::ParticleMaterial& particle,
    const GpuReal particleTemperatureK,
    const GpuReal particleDiameterM,
    const GpuReal inverseAdhesionEfficiency,
    const GpuReal contactAngleCosine
) noexcept
{
    const GpuReal cosine = clampCapillary
    (
        contactAngleCosine,
        -GPU_R(1.0),
        GPU_R(1.0)
    );
    const GpuReal diameter3 =
        particleDiameterM*particleDiameterM*particleDiameterM;
    const GpuReal volumeM3 = capillaryPi*diameter3/GPU_R(6.0);
    const GpuReal oneMinus = GPU_R(1) - cosine;
    const GpuReal capDenominator = (GPU_R(2) + cosine)*oneMinus*oneMinus;
    if (!(capDenominator > 0) || !(cosine > -GPU_R(1)) || !(diameter3 > 0))
        return {false,0,cosine,0};

    const GpuReal capRadiusM =
        std::cbrt(GPU_R(3.0)*volumeM3/(capillaryPi*capDenominator));
    const GpuReal contactAreaM2 =
        capillaryPi*capRadiusM*capRadiusM*oneMinus*(GPU_R(1) + cosine);
    const GpuReal workOfAdhesionJM2 =
        aluminaSurfaceEnergy(particleTemperatureK)*(GPU_R(1.0) + cosine);
    const GpuReal physicalMassKg = particle.sphereMass(particleDiameterM);
    const GpuReal adhesionSpecificEnergyJkg =
        inverseAdhesionEfficiency*workOfAdhesionJM2*contactAreaM2/physicalMassKg;

    const bool valid =
        finiteCapillaryValue(contactAreaM2)
     && finiteCapillaryValue(adhesionSpecificEnergyJkg);
    return
    {
        valid,
        adhesionSpecificEnergyJkg,
        cosine,
        contactAreaM2
    };
}

GPU_CAPILLARY_HD inline CapillaryContactDamageResult
applyCapillaryContactDamage
(
    const CapillaryDetachmentState& capillary,
    const GpuReal currentContactAreaM2,
    const GpuReal sampledSpecificEnergyJkg
) noexcept
{
    if (!capillary.valid || !(capillary.equilibriumContactAreaM2 > 0))
        return {false,false,0,0,0};
    const GpuReal adhesionSpecificEnergyPerArea =
        capillary.adhesionSpecificEnergyJkg
       /capillary.equilibriumContactAreaM2;
    const GpuReal remainingAdhesionSpecificEnergy =
        adhesionSpecificEnergyPerArea*currentContactAreaM2;

    if (sampledSpecificEnergyJkg >= remainingAdhesionSpecificEnergy)
    {
        const GpuReal residual =
            sampledSpecificEnergyJkg - remainingAdhesionSpecificEnergy;
        return
        {
            finiteCapillaryValue(residual),
            true,
            GPU_R(0.0),
            currentContactAreaM2,
            residual
        };
    }

    const GpuReal consumedAreaM2 =
        sampledSpecificEnergyJkg/adhesionSpecificEnergyPerArea;
    const GpuReal remainingAreaM2 =
        currentContactAreaM2 - consumedAreaM2;
    const bool valid =
        finiteCapillaryValue(consumedAreaM2)
     && finiteCapillaryValue(remainingAreaM2);
    return
    {
        valid,
        false,
        remainingAreaM2,
        consumedAreaM2,
        GPU_R(0.0)
    };
}

}
}

#undef GPU_CAPILLARY_HD

#endif

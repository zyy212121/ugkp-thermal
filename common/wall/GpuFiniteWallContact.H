#include "thermal/ParticleSurfaceState.H"
#include "GpuPrecisionTypes.H"
#include "wall/ParticleWallState.H"
#ifndef GPU_THERMAL_GPU_FINITE_WALL_CONTACT_H
#define GPU_THERMAL_GPU_FINITE_WALL_CONTACT_H

#include "wall/FiniteWallContactImpact.H"
#include "GpuWallInterfaceHeat.H"

#include <cmath>
#include <limits>
#include <cfloat>

#if defined(__CUDACC__)
#define GPU_FINITE_CONTACT_HD __host__ __device__
#else
#define GPU_FINITE_CONTACT_HD
#endif

namespace Foam
{
namespace gpuThermal
{
constexpr int finiteContactThermalRingCount = 8;

constexpr GpuReal defaultWallDensityKgM3 = GPU_R(1800.0);
constexpr GpuReal defaultWallSpecificHeatJkgK = GPU_R(710.0);
constexpr GpuReal defaultWallConductivityWmK = GPU_R(100.0);

GPU_FINITE_CONTACT_HD inline GpuReal clampFiniteContact
(
    const GpuReal x,
    const GpuReal lo,
    const GpuReal hi
) noexcept
{
    return x < lo ? lo : (x > hi ? hi : x);
}

GPU_FINITE_CONTACT_HD inline GpuReal normalizedKinematicArea
(
    const GpuReal normalizedAge,
    const GpuReal peakTimeFraction,
    const GpuReal maximumArea = 0, const GpuReal diameter = 0, const bool coldWall1D = false
) noexcept
{
    if (!(normalizedAge > GPU_R(0.0)) || normalizedAge >= GPU_R(1.0))
    {
        return GPU_R(0.0);
    }
    const GpuReal theta = clampFiniteContact(normalizedAge, GPU_R(0.0), GPU_R(1.0));
    const GpuReal peak = clampFiniteContact(peakTimeFraction, GPU_R(0.0), GPU_R(1.0));
    if (!(peak > GPU_R(0.0)))
    {
        if (coldWall1D) return coldWallRecoilArea(theta, maximumArea, diameter);
        const GpuReal cosine = std::cos(GPU_R(0.5)*finiteContactPi*theta);
        return cosine*cosine;
    }
    if (!(peak < GPU_R(1.0)))
    {
        return theta*(GPU_R(2.0) - theta);
    }
    if (theta <= peak)
    {
        const GpuReal x = theta/peak;
        return x*(GPU_R(2.0) - x);
    }
    const GpuReal y = (theta - peak)/(GPU_R(1.0) - peak);
    if (coldWall1D) return coldWallRecoilArea(y, maximumArea, diameter);
    const GpuReal cosine = std::cos(GPU_R(0.5)*finiteContactPi*y);
    return cosine*cosine;
}

GPU_FINITE_CONTACT_HD inline GpuReal finiteContactWallConductanceTimeIntegral
(
    const GpuReal maximumAreaM2,
    const GpuReal contactAreaM2,
    const GpuTime contactDurationS,
    const GpuReal peakTimeFraction,
    const GpuTime profileAge0S,
    const GpuTime deltaTSeconds,
    const GpuReal contactAreaScale,
    const GpuReal interfaceResistanceM2KW,
    const GpuReal particleAdditionalResistanceM2KW,
    const GpuReal wallEffusivityWsHalfM2K,
    const bool wallTransientResistance
) noexcept
{
    if (!(contactAreaM2 > GPU_R(0.0)))
    {
        return GPU_R(0.0);
    }
    if (deltaTSeconds == GPU_R(0.0))
    {
        return GPU_R(0.0);
    }
    const GpuReal ringArea =
        maximumAreaM2/static_cast<GpuReal>(finiteContactThermalRingCount);
    GpuReal total = GPU_R(0.0);
    for (int ring = 0; ring < finiteContactThermalRingCount; ++ring)
    {
        const GpuReal ringInnerArea = static_cast<GpuReal>(ring)*ringArea;
        const GpuReal ringWetArea = clampFiniteContact
        (
            contactAreaM2 - ringInnerArea,
            GPU_R(0.0),
            ringArea
        );
        if (!(ringWetArea > GPU_R(0.0)))
        {
            continue;
        }
        const GpuReal radialFraction =
            (static_cast<GpuReal>(ring) + GPU_R(0.5))
           /static_cast<GpuReal>(finiteContactThermalRingCount);
        const GpuReal spreadCoordinate =
            GPU_R(1.0) - std::sqrt(clampFiniteContact(GPU_R(1.0) - radialFraction, GPU_R(0.0), GPU_R(1.0)));
        const GpuTime firstWetAgeS =
            contactDurationS*peakTimeFraction*spreadCoordinate;
        const GpuTime localAge0S = profileAge0S > firstWetAgeS
          ? profileAge0S - firstWetAgeS
          : GPU_R(0.0);
        const GpuTime profileAge1S = profileAge0S + deltaTSeconds;
        const GpuTime localAge1S = profileAge1S > firstWetAgeS
          ? profileAge1S - firstWetAgeS
          : GPU_R(0.0);
        const GpuReal contribution = wallInterfaceConductanceTimeIntegral
        (
            ringWetArea,
            contactAreaScale,
            localAge0S,
            localAge1S,
            interfaceResistanceM2KW,
            particleAdditionalResistanceM2KW,
            wallEffusivityWsHalfM2K,
            wallTransientResistance
        );

        total += contribution;
    }
    return total;
}

GPU_FINITE_CONTACT_HD inline GpuReal combinedContactEffusivityFromWallEffusivity
(
    const ugkwp::ParticleMaterial& properties,
    const GpuReal particleTemperatureK,
    const GpuReal wallEffusivity
) noexcept
{
    const AluminaLiquidProperties material =
        liquidAluminaProperties(properties,particleTemperatureK);
    if (!material.valid || !(wallEffusivity > GPU_R(0.0))
     || !finiteContactValue(wallEffusivity))
    {
        return -GPU_R(1.0);
    }
    const GpuReal particle = std::sqrt
    (
        material.thermalConductivityWmK*material.densityKgM3
       *material.specificHeatJkgK
    );
    return particle*wallEffusivity/(particle + wallEffusivity);
}

GPU_FINITE_CONTACT_HD inline GpuReal combinedContactEffusivity
(
    const ugkwp::ParticleMaterial& properties,
    const GpuReal particleTemperatureK,
    const GpuReal wallDensityKgM3 = defaultWallDensityKgM3,
    const GpuReal wallSpecificHeatJkgK = defaultWallSpecificHeatJkgK,
    const GpuReal wallConductivityWmK = defaultWallConductivityWmK
) noexcept
{
    const GpuReal wall = std::sqrt
    (
        wallConductivityWmK*wallDensityKgM3*wallSpecificHeatJkgK
    );
    if
    (
        !(wallDensityKgM3 > GPU_R(0.0))
     || !(wallSpecificHeatJkgK > GPU_R(0.0))
     || !(wallConductivityWmK > GPU_R(0.0))
     || !finiteContactValue(wall)
    )
    {
        return -GPU_R(1.0);
    }
    return combinedContactEffusivityFromWallEffusivity
    (
        properties, particleTemperatureK, wall
    );
}

}
}

#undef GPU_FINITE_CONTACT_HD

#endif

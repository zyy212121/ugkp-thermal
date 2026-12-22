#ifndef GPU_THERMAL_FINITE_WALL_CONTACT_IMPACT_H
#define GPU_THERMAL_FINITE_WALL_CONTACT_IMPACT_H

#include "wall/GpuAluminaProperties.H"
#include "wall/ColdWallRecoil.H"

#include <cfloat>
#include <cmath>
#include <limits>

#if defined(__CUDACC__)
#define GPU_CONTACT_IMPACT_HD __host__ __device__
#else
#define GPU_CONTACT_IMPACT_HD
#endif

namespace Foam
{
namespace gpuThermal
{

constexpr GpuReal finiteContactPi = GPU_R(3.141592653589793238462643383279502884);

GPU_CONTACT_IMPACT_HD inline GpuReal sphericalCapContactArea
(
    const GpuReal particleDiameterM,
    const GpuReal contactAngleCosine
) noexcept
{
    const GpuReal cosine = clampAlumina
    (
        contactAngleCosine,
        -GPU_R(1.0),
        GPU_R(1.0)
    );
    const GpuReal diameter3 =
        particleDiameterM*particleDiameterM*particleDiameterM;
    const GpuReal volumeM3 = finiteContactPi*diameter3/GPU_R(6.0);
    const GpuReal oneMinus = GPU_R(1) - cosine;
    const GpuReal capDenominator = (GPU_R(2) + cosine)*oneMinus*oneMinus;
    if (!(capDenominator > 0) || !(cosine > -GPU_R(1)) || !(diameter3 > 0))
        return GPU_R(0);

    const GpuReal capRadiusM =
        std::cbrt(GPU_R(3.0)*volumeM3/(finiteContactPi*capDenominator));
    const GpuReal contactAreaM2 =
        finiteContactPi*capRadiusM*capRadiusM*oneMinus*(GPU_R(1) + cosine);
    return contactAreaM2;
}

struct FiniteWallContactImpact
{
    bool valid;
    GpuReal betaMax;
    GpuReal maximumAreaM2;
    GpuTime contactDurationS;
    GpuReal peakTimeFraction;
    GpuReal physicalMassKg;
    GpuReal weber;
    GpuReal ohnesorge;
    // No root of the spreading energy balance: the footprint is the equilibrium cap branch.
    bool sphericalCap;
    GpuTime capillaryTimeS;
};

template<class Real>
GPU_CONTACT_IMPACT_HD inline bool finiteContactValue(const Real x) noexcept
{
    return x == x && x >= -std::numeric_limits<Real>::max()
        && x <= std::numeric_limits<Real>::max();
}

GPU_CONTACT_IMPACT_HD inline GpuReal finiteContactPhi
(
    const GpuReal beta,
    const GpuReal oneMinusCosContactAngle
) noexcept
{
    return GPU_R(2.0)/(GPU_R(3.0)*beta)
         + GPU_R(0.25)*beta*beta*oneMinusCosContactAngle - GPU_R(1.0);
}

template<class Real>
struct CorrectedSpreadBalance
{
    Real viscous;
    Real surface;
    Real impactEnergy;
    Real surfaceResidualAtOne;

    GPU_CONTACT_IMPACT_HD CorrectedSpreadBalance
    (
        const Real weber, const Real ohnesorge, const Real cosine
    ) noexcept
    :
        viscous(ohnesorge*Real(1.0/(0.61*0.61*0.61*0.61*0.61*0.61))),
        surface(Real(3)*(Real(1) - cosine)),
        impactEnergy(std::fma(Real(23.3), ohnesorge, weber)),
        surfaceResidualAtOne(std::fma(Real(-3), cosine, Real(-1)))
    {}

    GPU_CONTACT_IMPACT_HD Real residualTimesBeta(const Real beta) const noexcept
    {
        const Real beta2 = beta*beta;
        const Real offset = beta - Real(1);
        const Real work = std::fma(viscous, beta2*beta2*beta2, -impactEnergy);
        const Real capillary = std::fma
        (
            surfaceResidualAtOne, Real(3)*beta - Real(2),
            surface*offset*offset*(beta + Real(2))
        );
        return std::fma(beta, work, capillary);
    }

    GPU_CONTACT_IMPACT_HD Real energy() const noexcept
    {
        return Real(12) + impactEnergy;
    }

    GPU_CONTACT_IMPACT_HD Real upperBound() const noexcept
    {
        const Real viscousBound = std::pow(energy()/viscous, Real(1)/Real(6));
        return surface > Real(0) ? std::fmin(viscousBound, std::sqrt(energy()/surface)) : viscousBound;
    }

    GPU_CONTACT_IMPACT_HD Real upperRoot(Real lower, Real upper) const noexcept
    {
        Real beta = upper;
        for (int i = 0; i < std::numeric_limits<Real>::digits; ++i)
        {
            const Real residual = residualTimesBeta(beta);
            if (residual == Real(0)) break;
            if (residual < Real(0)) lower = beta;
            else upper = beta;

            const Real beta2 = beta*beta;
            const Real slope = std::fma(std::fma(Real(7)*viscous, beta2*beta2, Real(3)*surface),
                                        beta2, -energy());
            const Real next = beta - residual/slope;
            if (next == beta) break;
            beta = next > lower && next < upper ? next : lower + Real(0.5)*(upper - lower);
            if (beta == lower || beta == upper) break;
        }
        return beta;
    }
};

GPU_CONTACT_IMPACT_HD inline GpuReal correctedSpreadResidual
(
    const GpuReal beta, const GpuReal weber, const GpuReal ohnesorge,
    const GpuReal oneMinusCosContactAngle
) noexcept
{
    const GpuReal ratio = beta/GPU_R(0.61);
    const GpuReal ratio2 = ratio*ratio;
    return ohnesorge*(ratio2*ratio2*ratio2 - GPU_R(23.3)) - weber
         + GPU_R(12)*finiteContactPhi(beta, oneMinusCosContactAngle);
}

// The minimum of G(beta) satisfies beta^3 (3 viscous beta^4 + surface) = 4.
// A Halley step on this increasing polynomial seeds the critical footprint.
template<class Real>
GPU_CONTACT_IMPACT_HD inline Real criticalSpreadUpdate
(
    const CorrectedSpreadBalance<Real>& balance, const Real beta
) noexcept
{
    const Real beta2 = beta*beta;
    const Real v = Real(3)*balance.viscous*beta2*beta2;
    const Real residual = std::fma(beta*beta2, v + balance.surface, Real(-4));
    const Real slope = beta2*(Real(7)*v + Real(3)*balance.surface);
    const Real halfCurvature = beta*(Real(21)*v + Real(3)*balance.surface);
    return beta - residual*slope/std::fma(-residual, halfCurvature, slope*slope);
}

struct SubcriticalSpread
{
    double criticalSpread;
    double speedFraction;
};

GPU_CONTACT_IMPACT_HD inline GpuReal weakMaximumSpreadFactor
(
    const CorrectedSpreadBalance<GpuReal>& estimate, const CorrectedSpreadBalance<double>& balance,
    const GpuReal weber, SubcriticalSpread* subcritical
) noexcept
{
    const double roundoff = DBL_EPSILON*(balance.energy() + 8.0);
    const GpuReal first = criticalSpreadUpdate(estimate, GPU_R(1));
    double beta = criticalSpreadUpdate(estimate, first);
    double residual = balance.residualTimesBeta(beta);
    for (int i = 0; residual >= -roundoff && i < std::numeric_limits<double>::digits; ++i)
    {
        const double beta2 = beta*beta;
        const double v = 3.0*balance.viscous*beta2*beta2;
        const double force = std::fma(beta*beta2, v + balance.surface, -4.0);
        const double correction = force/(beta2*(7.0*v + 3.0*balance.surface));
        if (std::abs(correction) <= DBL_EPSILON*beta) break;
        beta -= correction;
        residual = balance.residualTimesBeta(beta);
    }
    if (residual < -roundoff)
    {
        return static_cast<GpuReal>(balance.upperRoot(beta, 1.0));
    }
    if (residual <= roundoff) return static_cast<GpuReal>(beta);
    // residual/beta = We_critical - We. The harmonic area amplitude scales with speed.
    if (subcritical)
    {
        *subcritical = {beta, std::sqrt(weber/(weber + residual/beta))};
    }
    return GPU_R(0);
}

GPU_CONTACT_IMPACT_HD inline GpuReal correctedMaximumSpreadFactor
(
    const GpuReal weber, const GpuReal ohnesorge, const GpuReal contactAngleCosine,
    SubcriticalSpread* subcritical = nullptr
) noexcept
{
    if (!finiteContactValue(weber) || !finiteContactValue(ohnesorge)
     || !finiteContactValue(contactAngleCosine) || !(ohnesorge > GPU_R(0)))
    {
        return std::numeric_limits<GpuReal>::quiet_NaN();
    }

    const CorrectedSpreadBalance<GpuReal> balance
    (
        weber, ohnesorge, contactAngleCosine
    );
    if (balance.residualTimesBeta(GPU_R(1)) < -GPU_REAL_EPSILON*balance.energy())
    {
        return balance.upperRoot(GPU_R(1), balance.upperBound());
    }

    const CorrectedSpreadBalance<double> precise(weber, ohnesorge, contactAngleCosine);
    if (precise.residualTimesBeta(1.0) <= 0.0)
    {
        return static_cast<GpuReal>(precise.upperRoot(1.0, precise.upperBound()));
    }
    if (!subcritical)
    {
        const double scaledEnergy = precise.energy()/12.0;
        if (scaledEnergy*scaledEnergy*scaledEnergy < 0.25*precise.surface) return GPU_R(0);
    }
    return weakMaximumSpreadFactor(balance, precise, weber, subcritical);
}

GPU_CONTACT_IMPACT_HD inline GpuTime nonOscillatingRecoilDuration
(
    const GpuReal excessDampingSquared, const GpuTime inverseNaturalFrequency
) noexcept
{
    const GpuReal gap = std::sqrt(excessDampingSquared);
    const GpuReal inverseSlowRate = std::sqrt(GPU_R(1) + excessDampingSquared) + gap;
    const GpuReal rateSeparation = GPU_R(2)*gap*inverseSlowRate;
    constexpr GpuReal relativeAreaAtRelease = FLT_EPSILON;
    const GpuReal logRadiusRatio = -GPU_R(0.5)*std::log(relativeAreaAtRelease);
    GpuReal elapsed = GPU_R(2)*logRadiusRatio;
    for (int i = 0; i < std::numeric_limits<GpuReal>::digits; ++i)
    {
        const GpuReal transient = rateSeparation > GPU_R(0)
          ? -std::expm1(-rateSeparation*elapsed)/rateSeparation : elapsed;
        const GpuReal next = logRadiusRatio + std::log1p(transient);
        if (next >= elapsed) break;
        elapsed = next;
    }
    return inverseNaturalFrequency*inverseSlowRate*elapsed;
}

GPU_CONTACT_IMPACT_HD inline FiniteWallContactImpact evaluateFiniteWallContactImpact
(
    const ugkwp::ParticleMaterial& particle,
    const GpuReal particleTemperatureK, const GpuReal diameterM,
    const GpuReal normalSpeedMps, const GpuReal contactAngleCosine,
    const bool coldWall1D = false
) noexcept
{
    const AluminaLiquidProperties material = liquidAluminaProperties(particle,particleTemperatureK);
    const GpuReal weber = material.densityKgM3*normalSpeedMps*normalSpeedMps*diameterM
        /material.surfaceTensionNM;
    const GpuReal ohnesorge = material.viscosityPaS
        /std::sqrt(material.densityKgM3*material.surfaceTensionNM*diameterM);
    const bool matchSubcritical = coldWall1D && weber > GPU_R(0);
    SubcriticalSpread subcritical;
    const GpuReal spreadRoot = correctedMaximumSpreadFactor
    (
        weber, ohnesorge, contactAngleCosine, matchSubcritical ? &subcritical : nullptr
    );
    const bool useSphericalCap = spreadRoot == GPU_R(0);
    const GpuReal projectedArea = (finiteContactPi/GPU_R(4))*diameterM*diameterM;
    GpuReal beta = spreadRoot;
    GpuReal maximumArea;
    if (useSphericalCap)
    {
        maximumArea = sphericalCapContactArea(diameterM, contactAngleCosine);
        if (matchSubcritical)
        {
            const double criticalArea = projectedArea*(subcritical.criticalSpread*subcritical.criticalSpread);
            maximumArea = static_cast<GpuReal>
            (
                std::fma(subcritical.speedFraction, criticalArea - maximumArea, maximumArea)
            );
        }
        beta = std::sqrt(maximumArea/projectedArea);
    }
    else
    {
        maximumArea = projectedArea*beta*beta;
    }

    const GpuTime capillaryTime = std::sqrt
    (
        material.densityKgM3*diameterM*diameterM*diameterM/material.surfaceTensionNM
    );
    const GpuTime inverseNaturalFrequency = capillaryTime/GPU_R(8);
    const GpuReal criticalDiameter = GPU_R(6.25)*material.viscosityPaS*material.viscosityPaS
        /(material.densityKgM3*material.surfaceTensionNM);
    const GpuReal frequencyRatioSquared = (diameterM - criticalDiameter)/diameterM;
    GpuTime spreadingDuration = 0;
    GpuTime recoilDuration;
    if (frequencyRatioSquared > GPU_R(0))
    {
        const GpuReal frequencyRatio = std::sqrt(frequencyRatioSquared);
        const GpuReal phase = std::atan2(frequencyRatio, GPU_R(2.5)*ohnesorge);
        const GpuTime inverseDampedFrequency = inverseNaturalFrequency/frequencyRatio;
        recoilDuration = (finiteContactPi - phase)*inverseDampedFrequency;
        if (useSphericalCap) spreadingDuration = phase*inverseDampedFrequency;
    }
    else
    {
        recoilDuration = nonOscillatingRecoilDuration(-frequencyRatioSquared, inverseNaturalFrequency);
    }
    // The footprint selection is complete. Both positive footprints use the same dynamics.
    if (coldWall1D && maximumArea > GPU_R(0))
    {
        spreadingDuration = GpuTime(0.5)*beta*
            (weber < GPU_R(1) ? capillaryTime : GpuTime(diameterM)/normalSpeedMps);
        recoilDuration = coldWallRecoilDuration(recoilDuration, capillaryTime);
    }
    else if (!useSphericalCap)
    {
        spreadingDuration = GpuTime(0.5)*beta*diameterM/normalSpeedMps;
    }
    const GpuTime duration = spreadingDuration + recoilDuration;
    const GpuReal peakTimeFraction = static_cast<GpuReal>(spreadingDuration/duration);
    const GpuReal physicalMass = particle.sphereMass(diameterM);
    const bool valid = finiteContactValue(beta) && finiteContactValue(spreadingDuration)
        && finiteContactValue(recoilDuration) && finiteContactValue(duration)
        && finiteContactValue(physicalMass) && finiteContactValue(peakTimeFraction)
        && finiteContactValue(maximumArea) && maximumArea >= 0 && physicalMass > 0
        && duration > 0 && peakTimeFraction >= 0 && peakTimeFraction <= 1
        && finiteContactValue(weber) && finiteContactValue(ohnesorge);
    return {valid, beta, maximumArea, duration, peakTimeFraction, physicalMass, weber, ohnesorge, useSphericalCap, capillaryTime};
}

}
}

#undef GPU_CONTACT_IMPACT_HD

#endif

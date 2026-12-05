#pragma once
#include <cfloat>
#include <cmath>

#ifdef __CUDACC__
#define UGKP_RECOIL_HD __host__ __device__
#else
#define UGKP_RECOIL_HD
#endif

namespace Foam { namespace gpuThermal {

template<class Real>
struct ColdWallContactCooling
{
    Real wallTemperatureK{};
    Real wallEffusivity{};
    Real heatEfficiency{};
    Real interfaceResistance{};
    Real meltingTemperatureK{};
    Real latentHeatJkg{};
    Real solidDensityKgM3{};
    bool transientWallResistance{};
};

template<class Time>
struct ColdWallContactTimes
{
    Time spreading;
    Time recoil;
};

template<class Real>
UGKP_RECOIL_HD inline Real coldWallRoundedWeight(const Real thicknessToRadius) noexcept
{
    constexpr Real quarterCycle = Real(3.14159265358979323846/16.0);
    const Real aspectSquared = thicknessToRadius*thicknessToRadius;
    return aspectSquared/(aspectSquared + quarterCycle*quarterCycle);
}

template<class Time>
UGKP_RECOIL_HD inline Time coldWallHalfCycle
(
    const Time inverseFrequency, const Time damping
) noexcept
{
    constexpr Time pi = Time(3.14159265358979323846);
    // The decay envelope supplies a finite end point when there is no zero crossing.
    const Time logRadius = -Time(0.5)*std::log(Time(FLT_EPSILON));
    const Time criticalEnd = logRadius + std::log1p(Time(2)*logRadius);
    if (damping >= Time(1))
    {
        const Time inverseSlowRate = damping + std::sqrt((damping - Time(1))*(damping + Time(1)));
        return inverseFrequency*inverseSlowRate*criticalEnd;
    }
    const Time dampedFrequencyRatio = std::sqrt((Time(1) - damping)*(Time(1) + damping));
    return inverseFrequency*std::fmin(pi/dampedFrequencyRatio, criticalEnd);
}

template<class Time>
struct ColdWallCoolingDrag
{
    Time sensibleEnergy;
    Time inverseHeatCapacity;
    Time inverseFilmThickness;
    Time energyScale;
    Time inverseCombinedEffusivity;
    Time interfaceResistance;
    Time diffusivity;
    Time impactTemperature;
    Time viscosityActivationK;
    Time inverseLatentHeat;
    Time densityRatio;

    UGKP_RECOIL_HD inline Time multiplier(const Time exposureRoot) const noexcept
    {
        constexpr Time sqrtPi = Time(1.7724538509055160273);
        const Time energy = energyScale*exposureRoot/
        (
            inverseCombinedEffusivity*sqrtPi/Time(2) + interfaceResistance/exposureRoot
        );
        const Time liquidCooling = std::fmin(sensibleEnergy, energy)*inverseHeatCapacity;
        // Integral of the diffusive temperature profile, weighted by the wall shear.
        const Time coolingDepth = Time(2)*std::sqrt(diffusivity)*exposureRoot
            *inverseFilmThickness/sqrtPi;
        const Time warmDepth = std::fmax(Time(0), Time(1) - coolingDepth);
        const Time shearWeight = Time(1) - warmDepth*warmDepth*warmDepth;
        const Time viscosityChange = std::expm1
        (
            viscosityActivationK*liquidCooling/
            (impactTemperature*(impactTemperature - liquidCooling))
        );
        const Time solidMass = std::fmin
        (
            Time(1), std::fmax(Time(0), energy - sensibleEnergy)*inverseLatentHeat
        );
        const Time liquidMass = Time(1) - solidMass;
        const Time liquidVolume = liquidMass/(liquidMass + densityRatio*solidMass);
        const Time resolvedVolume = std::fmax(liquidVolume, Time(FLT_EPSILON));
        // Differential effective viscosity of a dilute suspension, extended to a finite solid volume.
        const Time viscosityRatio = Time(1)/
            (resolvedVolume*resolvedVolume*std::sqrt(resolvedVolume));
        return std::fma(shearWeight, viscosityChange, Time(1))*viscosityRatio;
    }
};

template<class Time, class Real, class Material>
UGKP_RECOIL_HD inline ColdWallContactTimes<Time> coldWallContactTimes
(
    const Time capillaryTime,
    const Real maximumSpread,
    const Real diameter,
    const ColdWallContactTimes<Time>& filmTimes,
    const Real contactAngleCosine,
    const Real ohnesorge,
    const Material& material,
    const Real aluminaMolarMass,
    const Real viscosityActivationK,
    const ColdWallContactCooling<Real>& cooling
) noexcept
{
    constexpr Time pi = Time(3.14159265358979323846);
    constexpr Time avogadro = Time(6.02214076e23);
    const Time beta = std::fmax(Time(maximumSpread), Time(1));
    const Time inverseBeta = Time(1)/beta;
    const Time inverseBetaCubed = inverseBeta*inverseBeta*inverseBeta;
    const Time diameterM = Time(diameter);
    const Time filmThickness = Time(2.0/3.0)*diameterM*inverseBeta*inverseBeta;
    const Time aspect = Time(4.0/3.0)*inverseBetaCubed;
    const Time roundedWeight = coldWallRoundedWeight(aspect);
    if (!(roundedWeight > Time(0))) return filmTimes;

    // Volume of a spherical cap with the same liquid volume and peak footprint.
    const Time capHeightToRadius = Time(2)*std::sinh
    (
        std::asinh(Time(4)*inverseBetaCubed)/Time(3)
    );
    const Time heightRatioSquared = capHeightToRadius*capHeightToRadius;
    const Time radialMassFraction =
        (Time(10) + heightRatioSquared*(Time(5) + heightRatioSquared))/
        (Time(30) + Time(10)*heightRatioSquared);
    const Time stiffness = Time(12)*(Time(1) - Time(contactAngleCosine)
        + Time(8.0/3.0)*inverseBetaCubed);
    const Time inverseFrequency = capillaryTime*std::sqrt(radialMassFraction/stiffness);
    const Time radius = beta*diameterM/Time(2);
    const Time wedgeExtent = radius*std::fmin(Time(1), capHeightToRadius);
    const Time molecularLength =
        std::cbrt(Time(aluminaMolarMass)/(Time(material.densityKgM3)*avogadro));

    const Time angle = Time(2)*std::atan(capHeightToRadius);
    const Time sine = std::sin(angle);
    const Time angleFactor = angle > Time(0.001)
        ? Time(2)*sine*sine/(angle - sine*std::cos(angle)) : Time(3)/angle;
    const Time damping = Time(3)*beta*Time(ohnesorge)*angleFactor*
        std::fmax(Time(0), std::log(wedgeExtent/molecularLength))*
        (inverseFrequency/capillaryTime)/radialMassFraction;
    Time roundTime = coldWallHalfCycle(inverseFrequency, damping);
    // The footprint occupies one radial leg on approach, and the radial and axial legs on return.
    const Time spreadingFraction = Time(1)/(Time(2) + capHeightToRadius);

    if
    (
        cooling.heatEfficiency > Real(0)
     && cooling.wallTemperatureK < material.temperatureK
     && cooling.latentHeatJkg > Real(0) && cooling.solidDensityKgM3 > Real(0)
     && (!cooling.transientWallResistance || cooling.wallEffusivity > Real(0))
    )
    {
        const Time heatCapacity = Time(material.specificHeatJkgK);
        const Time density = Time(material.densityKgM3);
        const Time diffusivity = Time(material.thermalConductivityWmK)/(density*heatCapacity);
        const Time inverseEffusivity = Time(1)/std::sqrt
        (
            density*heatCapacity*Time(material.thermalConductivityWmK)
        );
        const Time inverseWallEffusivity = cooling.transientWallResistance
            ? Time(1)/Time(cooling.wallEffusivity) : Time(0);
        const Time impactTemperature = Time(material.temperatureK);
        const Time sensibleEnergy = heatCapacity*std::fmax
        (
            Time(0), impactTemperature - Time(cooling.meltingTemperatureK)
        );
        const ColdWallCoolingDrag<Time> coolingDrag
        {
            sensibleEnergy, Time(1)/heatCapacity, Time(1)/filmThickness,
            Time(cooling.heatEfficiency)*(impactTemperature - Time(cooling.wallTemperatureK))
                /(density*filmThickness),
            inverseEffusivity + inverseWallEffusivity, Time(cooling.interfaceResistance),
            diffusivity, impactTemperature, Time(viscosityActivationK),
            Time(1)/Time(cooling.latentHeatJkg), density/Time(cooling.solidDensityKgM3)
        };

        // Mean wet age is the integral of the normalized rounded footprint.
        const Time curvature = (Time(1) - filmThickness/diameterM)/Time(2);
        const Time meanRecoilArea =
            (Time(10)/(Time(3)*pi) - (Time(1) + curvature)/Time(2))/(Time(1) - curvature);
        const Time wetFraction = std::fma
        (
            spreadingFraction, Time(2.0/3.0) - meanRecoilArea, meanRecoilArea
        );
        const Time firstExposure = std::sqrt(wetFraction*roundTime);
        const Time predictedTime = coldWallHalfCycle
        (
            inverseFrequency, damping*coolingDrag.multiplier(firstExposure)
        );
        const Time meanExposure = Time(0.5)*(firstExposure + std::sqrt(wetFraction*predictedTime));
        roundTime = coldWallHalfCycle
        (
            inverseFrequency, damping*coolingDrag.multiplier(meanExposure)
        );
    }

    // Both displacements are available. Interpolate their rates so a slow rounded mode
    // cannot impose a lower time bound on the sheet.
    const Time filmWeight = Time(1) - roundedWeight;
    return
    {
        Time(1)/(filmWeight/filmTimes.spreading + roundedWeight/(spreadingFraction*roundTime)),
        Time(1)/(filmWeight/filmTimes.recoil + roundedWeight/((Time(1) - spreadingFraction)*roundTime))
    };
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallRecoilArea
(
    const Real phase, const Real maximumArea, const Real diameter
) noexcept
{
    if (!(phase > Real(0))) return Real(1);
    if (phase >= Real(1)) return Real(0);
    constexpr Real pi = Real(3.14159265358979323846);
    const Real inverseSpreadSquared = std::fmin
    (
        ((pi/Real(4))*diameter*diameter)/maximumArea, Real(1)
    );
    const Real aspect = Real(4.0/3.0)*inverseSpreadSquared*std::sqrt(inverseSpreadSquared);
    const Real roundedWeight = coldWallRoundedWeight(aspect);
    const Real cosine = std::fmax(std::cos((pi/Real(2))*phase), Real(0));
    const Real curvature = (Real(1) - Real(2.0/3.0)*inverseSpreadSquared)/Real(2);
    const Real roundedArea = cosine*std::fma(cosine, cosine - (Real(1) + curvature), Real(1))
        /(Real(1) - curvature);
    return std::fma(roundedWeight, roundedArea, (Real(1) - roundedWeight)*cosine*cosine);
}

} }

#undef UGKP_RECOIL_HD

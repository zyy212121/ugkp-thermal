#include "GpuFiniteWallContact.H"
#include "GpuParticleWallContactHeat.H"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    using namespace Foam::gpuThermal;
    const double tolerance = std::max(1.0e-12, 16.0*GPU_REAL_EPSILON);
    const double cosine145 = std::cos(145.0*finiteContactPi/180.0);

                                                                        
                                                                              
                                                                        
    const FiniteWallContactImpact captured = evaluateFiniteWallContactImpact
    (
        3505.4135874549224,
        2.1552432909104658e-5,
        3.1501331293961798,
        cosine145
    );
    assert(captured.valid);
    assert(std::fabs(captured.betaMax - 0.96213468) < 1.0e-6);
    assert(captured.maximumAreaM2 > 0.0);
    assert(captured.contactDurationS > 0.0);

                                                                        
    const FiniteWallContactImpact regular = evaluateFiniteWallContactImpact
    (
        3500.0,
        120.0e-6,
        20.0,
        cosine145
    );
    assert(regular.valid);
    assert(regular.betaMax > 1.0);
    assert(std::isfinite(regular.maximumAreaM2));
    assert(std::isfinite(regular.contactDurationS));

                                                                          
                                                                              
                                                                            
    const double defaultEffusivity = combinedContactEffusivity(3500.0);
    const double explicitEffusivity = combinedContactEffusivity
    (
        3500.0,
        1800.0,
        710.0,
        100.0
    );
    const double lowerConductivityEffusivity = combinedContactEffusivity
    (
        3500.0,
        1800.0,
        710.0,
        50.0
    );
    assert(defaultEffusivity == explicitEffusivity);
    assert(lowerConductivityEffusivity > 0.0);
    assert(lowerConductivityEffusivity < explicitEffusivity);

                                                                             
                                                              
    const FiniteWallContactImpact lowSpeed2 = evaluateFiniteWallContactImpact
    (
        3500.0,
        120.0e-6,
        2.0,
        cosine145
    );
    const FiniteWallContactImpact lowSpeed3 = evaluateFiniteWallContactImpact
    (
        3500.0,
        120.0e-6,
        3.0,
        cosine145
    );
    assert(lowSpeed2.valid);
    assert(lowSpeed3.valid);
    assert(lowSpeed2.betaMax > 1.08 && lowSpeed2.betaMax < 1.14);
    assert(lowSpeed3.betaMax > 1.27 && lowSpeed3.betaMax < 1.34);

    const double cosine30 = std::cos(30.0*finiteContactPi/180.0);
    const double cosine90 = std::cos(90.0*finiteContactPi/180.0);
    const FiniteWallContactImpact angle30 = evaluateFiniteWallContactImpact
    (
        3500.0, 120.0e-6, 2.0, cosine30
    );
    const FiniteWallContactImpact angle90 = evaluateFiniteWallContactImpact
    (
        3500.0, 120.0e-6, 2.0, cosine90
    );
    const FiniteWallContactImpact angle145 = evaluateFiniteWallContactImpact
    (
        3500.0, 120.0e-6, 2.0, cosine145
    );
    assert(angle30.valid && angle90.valid && angle145.valid);
    assert(angle30.betaMax > angle90.betaMax);
    assert(angle90.betaMax > angle145.betaMax);

    const double uncorrected30 =
        0.61*std::pow(23.3 + angle30.weber/angle30.ohnesorge, 1.0/6.0);
    const double oldUpperResidual30 = correctedSpreadResidual
    (
        uncorrected30,
        angle30.weber,
        angle30.ohnesorge,
        1.0 - cosine30
    );
    assert(oldUpperResidual30 <= 0.0);
    assert(angle30.betaMax > uncorrected30);

    const AluminaLiquidProperties lowSpeedMaterial =
        liquidAluminaProperties(3500.0);
    const double expectedSpreading =
        0.5*lowSpeed3.betaMax*120.0e-6/3.0;
    const double expectedCapillaryTime = std::sqrt
    (
        lowSpeedMaterial.densityKgM3*std::pow(120.0e-6, 3)
       /lowSpeedMaterial.surfaceTensionNM
    );
    const double expectedNaturalFrequency = 8.0/expectedCapillaryTime;
    const double expectedDampingRate =
        20.0*lowSpeedMaterial.viscosityPaS
       /(lowSpeedMaterial.densityKgM3*std::pow(120.0e-6, 2));
    const double expectedDampedFrequency = std::sqrt
    (
        expectedNaturalFrequency*expectedNaturalFrequency
      - expectedDampingRate*expectedDampingRate
    );
    const double expectedRecoil =
        (finiteContactPi - std::atan2
        (
            expectedDampedFrequency, expectedDampingRate
        ))/expectedDampedFrequency;
    const double expectedDuration = expectedSpreading + expectedRecoil;
    assert
    (
        std::fabs(lowSpeed3.contactDurationS - expectedDuration)
      <= tolerance*expectedDuration
    );
    assert
    (
        std::fabs
        (
            lowSpeed3.peakTimeFraction
          - expectedSpreading/expectedDuration
        ) <= tolerance
    );

    const auto cap = evaluateCapillaryDetachmentState(3500.0, 120.0e-6, 1.0, cosine145);
    const double expectedCapPeak = std::atan2(expectedDampedFrequency, expectedDampingRate)
        /expectedDampedFrequency;
    for (double speed : {1.0, 0.1, 0.01, 0.0})
    {
        const auto wet = evaluateFiniteWallContactImpact(3500.0, 120.0e-6, speed, cosine145);
        assert(wet.valid && std::fabs(wet.maximumAreaM2/cap.equilibriumContactAreaM2 - 1) < tolerance);
        assert(correctedMaximumSpreadFactor(wet.weber, wet.ohnesorge, cosine145) == 0);
        assert(std::fabs(wet.contactDurationS*wet.peakTimeFraction/expectedCapPeak - 1) < tolerance);
        assert(std::fabs(wet.contactDurationS/(expectedCapPeak + expectedRecoil) - 1) < tolerance);
        assert(normalizedKinematicArea(0, wet.peakTimeFraction) == 0);
        assert(normalizedKinematicArea(wet.peakTimeFraction, wet.peakTimeFraction) == 1);
        assert(normalizedKinematicArea(1, wet.peakTimeFraction) == 0);
    }

    const auto subunit = evaluateFiniteWallContactImpact(3500.0, 120.0e-6, 1.5, cosine145);
    assert(subunit.valid && std::fabs(subunit.betaMax - 0.970902335) < 1.0e-6);
    const double subunitSpread = 0.5*subunit.betaMax*120.0e-6/1.5;
    assert(std::fabs(subunit.contactDurationS*subunit.peakTimeFraction/subunitSpread - 1) < tolerance);
    assert(std::fabs(subunit.contactDurationS/(subunitSpread + expectedRecoil) - 1) < tolerance);
    const auto point = evaluateFiniteWallContactImpact(3500, 120.0e-6, 0.1, -1);
    assert(point.valid && point.maximumAreaM2 == 0 && point.betaMax == 0);

    const long double tangent = 0.875L;
    const long double oh = 0.02L;
    const long double viscous = oh/std::pow(0.61L, 6);
    const long double surface = 4/std::pow(tangent, 3) - 3*viscous*std::pow(tangent, 4);
    const GpuReal tangentCosine = static_cast<GpuReal>(1 - surface/3);
    const double tangentWeber = viscous*std::pow(tangent, 6) + surface*tangent*tangent
        + 8/tangent - 12 - 23.3L*oh;
    assert(correctedMaximumSpreadFactor(tangentWeber - 1.0e-5, oh, tangentCosine) == 0);
    const auto justAbove = correctedMaximumSpreadFactor(tangentWeber + 1.0e-5, oh, tangentCosine);
    assert(justAbove > tangent && justAbove < 1);
    if (sizeof(GpuReal) == sizeof(double))
    {
        const auto doubleRoot = correctedMaximumSpreadFactor(tangentWeber, oh, tangentCosine);
        assert(std::fabs(doubleRoot - tangent) < 1.0e-7);
    }

    const double criticalTime = nonOscillatingRecoilDuration(0, 1);
    const double criticalRadius = (1 + criticalTime)*std::exp(-criticalTime);
    assert(std::fabs(criticalRadius*criticalRadius/FLT_EPSILON - 1) < tolerance);
    const double diameter = 0.2e-6;
    const auto damped = evaluateFiniteWallContactImpact(3500, diameter, 2.0, cosine145);
    assert(damped.valid && damped.betaMax > 0 && damped.contactDurationS > 0);
    const double damping = 2.5*damped.ohnesorge;
    assert(damping > 1);
    const double omega = 8/std::sqrt(lowSpeedMaterial.densityKgM3*std::pow(diameter, 3)
        /lowSpeedMaterial.surfaceTensionNM);
    const double gap = std::sqrt(damping*damping - 1);
    const double recoil = damped.contactDurationS - 0.5*damped.betaMax*diameter/2.0;
    const double fast = omega*(damping + gap);
    const double slow = omega/(damping + gap);
    const double radius = (fast*std::exp(-slow*recoil) - slow*std::exp(-fast*recoil))/(fast - slow);
    assert(std::fabs(radius*radius/FLT_EPSILON - 1) < 8*tolerance);
    for (auto impact : {subunit, damped})
    {
        const auto peak = impact.peakTimeFraction;
        assert(peak > 0 && peak < 1);
        const auto beforeEnd = impact.maximumAreaM2*normalizedKinematicArea((1 + peak)/2, peak);
        const auto atEnd = impact.maximumAreaM2*normalizedKinematicArea(1, peak);
        assert(!reboundContactRelease(beforeEnd, 0, 0).detach);
        assert(reboundContactRelease(atEnd, 0, 0).detach);
    }

    const double areaTolerance = std::max(1.0e-14, 16.0*GPU_REAL_EPSILON);
    assert(std::fabs(normalizedKinematicArea(0.2, 0.2) - 1.0) < areaTolerance);
    assert(std::fabs(normalizedKinematicArea(0.1, 0.2) - 0.75) < areaTolerance);
    assert(std::fabs(normalizedKinematicArea(0.6, 0.2) - 0.5) < areaTolerance);

    const double wallEffusivity = std::sqrt(1800.0*710.0*100.0);
    const double age0 = 0.0;
    const double ageMid = 2.5e-6;
    const double age1 = 5.0e-6;
    const double resistance = 2.0e-7;
    const double integralFull = wallInterfaceResistanceTimeIntegral
    (
        age0, age1, resistance, wallEffusivity, true
    );
    const double integralSplit =
        wallInterfaceResistanceTimeIntegral
        (
            age0, ageMid, resistance, wallEffusivity, true
        )
      + wallInterfaceResistanceTimeIntegral
        (
            ageMid, age1, resistance, wallEffusivity, true
        );
    assert(integralFull > 0.0);
    assert(std::fabs(integralFull - integralSplit) <= tolerance*integralFull);
    const double zeroResistanceIntegral = wallInterfaceResistanceTimeIntegral
    (
        age0, age1, 0.0, wallEffusivity, true
    );
    const double zeroResistanceExpected =
        2.0*wallEffusivity*std::sqrt(age1)/std::sqrt(finiteContactPi);
    assert
    (
        std::fabs(zeroResistanceIntegral - zeroResistanceExpected)
      <= tolerance*zeroResistanceExpected
    );

    const double physicalMass = 2.0e-9;
    const double parcelMass = 8.0e-8;
    const double conductanceIntegral = 8.0e-7;
    const ParticleWallContactResult lumped = lumpedParticleWallInterfaceContact
    (
        3500.0,
        750.0,
        physicalMass,
        parcelMass,
        conductanceIntegral
    );
    assert(lumped.valid);
    assert(lumped.particleTemperatureK > 750.0);
    assert(lumped.particleTemperatureK < 3500.0);
    const double parcelEnergyFromEnthalpy =
        parcelMass
       *(
            aluminaSpecificEnthalpyJkg(3500.0)
          - aluminaSpecificEnthalpyJkg(lumped.particleTemperatureK)
        );
    assert
    (
        std::fabs(lumped.wallEnergyJ - parcelEnergyFromEnthalpy)
      <= tolerance*parcelEnergyFromEnthalpy
    );
    std::cout
        << "contact-angle betaMax: 30=" << angle30.betaMax
        << " 90=" << angle90.betaMax
        << " 145=" << angle145.betaMax
        << " oldUpperResidual30=" << oldUpperResidual30
        << '\n';
    return 0;
}

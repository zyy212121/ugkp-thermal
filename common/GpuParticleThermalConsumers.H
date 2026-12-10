#pragma once
#include "GpuParticleThermalCarry.H"

#if defined(__CUDACC__)
#define UGKWP_THERMAL_CONSUMER_HD __host__ __device__
#else
#define UGKWP_THERMAL_CONSUMER_HD
#endif
namespace ugkwp
{
struct ParticleWallThermalPublication
{
    bool valid;
    GpuReal wallEnergy;
};




template<class Storage, class Caloric>
UGKWP_THERMAL_CONSUMER_HD inline ParticleWallThermalPublication publishFiniteWallThermalHeat
(
    ParticleThermalCarry<Storage>& state,
    const GpuReal wallTemperature,
    const GpuReal physicalMass,
    const GpuReal parcelMass,
    const GpuReal conductanceIntegral,
    const Storage minimumTemperature,
    const Storage maximumTemperature,
    const Caloric& caloric,
    const int maximumIterations=96
)
{
    if (!(physicalMass>0.f) || !finiteThermalCarry(physicalMass)
        || !(parcelMass>=0.f) || !finiteThermalCarry(parcelMass)
        || !(conductanceIntegral>=0.f) || !finiteThermalCarry(wallTemperature)
        || !finiteThermalCarry(state.temperature))
        return {false,0.f};
    const GpuReal oldEnthalpy = effectiveParticleEnthalpy(state, caloric);
    const GpuReal oldTemperature = effectiveParticleTemperature(state,caloric);
    if (!finiteThermalCarry(oldEnthalpy) || !finiteThermalCarry(oldTemperature)) return {false,0.f};
    if (conductanceIntegral==0.f) return {true,0.f};

    const GpuReal delta=wallTemperature-oldTemperature;
    const GpuReal equilibriumHeat=caloric.enthalpyIncrement(oldTemperature,delta);
    const GpuReal cp=caloric.specificHeat(oldTemperature);
    if (!(cp>0.f) || !finiteThermalCarry(cp) || !finiteThermalCarry(equilibriumHeat)) return {false,0.f};
    const bool strong=conductanceIntegral/physicalMass>=cp;
    GpuReal proposedSpecificHeat=equilibriumHeat;
    if (finiteThermalCarry(conductanceIntegral)) {
        GpuReal lower=delta<0.f?delta:0.f,upper=delta>0.f?delta:0.f;
        for (int iteration=0;iteration<maximumIterations;++iteration) {
            const GpuReal middle=lower+.5f*(upper-lower);
            if(middle==lower||middle==upper)break;
            const GpuReal heat=caloric.enthalpyIncrement(oldTemperature,middle);

            const GpuReal residual=strong ? (physicalMass/conductanceIntegral)*heat+(middle-delta)
                : heat-(conductanceIntegral/physicalMass)*(delta-middle);
            if(!finiteThermalCarry(residual))return {false,0.f};
            if(residual<0.f)lower=middle;else upper=middle;
        }
        const GpuReal solvedDelta=lower+.5f*(upper-lower);

        proposedSpecificHeat=strong ? caloric.enthalpyIncrement(oldTemperature,solvedDelta)
            : (conductanceIntegral/physicalMass)*(delta-solvedDelta);
    }

    auto candidate=state;
    const auto publication=publishParticleThermalHeatImpl<true>
        (candidate,proposedSpecificHeat,minimumTemperature,maximumTemperature,caloric);
    const GpuReal wallEnergy=-parcelMass*publication.acceptedSpecificHeat;
    if(!publication.valid||!finiteThermalCarry(wallEnergy))return {false,0.f};
    state=candidate;
    return {true,wallEnergy};
}

template<class Storage, class Caloric>
UGKWP_THERMAL_CONSUMER_HD inline ParticleThermalPublication publishAffineRadiationThermalHeat
(
    ParticleThermalCarry<Storage>& state,
    const GpuReal scale,
    const GpuReal offset,
    const Storage minimumTemperature,
    const Storage maximumTemperature,
    const Caloric& caloric
)
{
    if (!finiteThermalCarry(scale) || !finiteThermalCarry(offset))
        return {false, false, 0.0f};
    if (scale == 1.0f && offset == 0.0f)
        return publishParticleThermalHeat(state, 0.0f, minimumTemperature, maximumTemperature, caloric);
    const GpuReal oldTemperature = effectiveParticleTemperature(state, caloric);
    const GpuReal temperatureIncrement = ::fma(scale - 1.0f, oldTemperature, offset);
    const GpuReal proposedTemperature = oldTemperature + temperatureIncrement;
    if (!finiteThermalCarry(oldTemperature) || !finiteThermalCarry(proposedTemperature))
        return {false, false, 0.0f};

    const GpuReal proposedSpecificHeat = caloric.enthalpyIncrement(oldTemperature, temperatureIncrement);


    if (scale >= 0.0f && scale <= 1.0f
        && proposedTemperature >= GpuReal(minimumTemperature)
        && proposedTemperature <= GpuReal(maximumTemperature))
        return publishParticleThermalHeat
            (state, proposedSpecificHeat, minimumTemperature, maximumTemperature, caloric);
    return publishParticleThermalHeatImpl<false>
        (state, proposedSpecificHeat, minimumTemperature, maximumTemperature, caloric);
}
}
#undef UGKWP_THERMAL_CONSUMER_HD

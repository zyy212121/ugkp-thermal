#pragma once
#include <cmath>
#include <limits>

#if defined(__CUDACC__)
#define UGKWP_THERMAL_CARRY_HD __host__ __device__
#else
#define UGKWP_THERMAL_CARRY_HD
#endif

namespace ugkwp
{

template<class TemperatureStorage>
struct ParticleThermalCarry
{
    TemperatureStorage temperature;
};
struct ParticleThermalPublication
{
    bool valid;
    bool limited;
    GpuReal acceptedSpecificHeat;
};
UGKWP_THERMAL_CARRY_HD inline bool finiteThermalCarry(const GpuReal x)
{
    return x==x && x<=3.4028234663852886e38f && x>=-3.4028234663852886e38f;
}

template<class Storage,class Caloric>
UGKWP_THERMAL_CARRY_HD inline GpuReal effectiveParticleEnthalpy
(const ParticleThermalCarry<Storage>& state,const Caloric& caloric)
{
    return caloric.enthalpy(GpuReal(state.temperature));
}

template<class Storage,class Caloric>
UGKWP_THERMAL_CARRY_HD inline GpuReal effectiveParticleTemperature
(const ParticleThermalCarry<Storage>& state,const Caloric& caloric)
{
    (void)caloric;
    return GpuReal(state.temperature);
}






template<bool LimitAcceptedHeat, bool TerminalPublication = false, class Storage,class Caloric>
UGKWP_THERMAL_CARRY_HD inline ParticleThermalPublication publishParticleThermalHeatImpl
(
    ParticleThermalCarry<Storage>& state,
    const GpuReal proposedSpecificHeat,
    const Storage minimumTemperature,
    const Storage maximumTemperature,
    const Caloric& caloric
)
{
    const GpuReal base=caloric.enthalpy(GpuReal(state.temperature));

    if (!TerminalPublication && (!finiteThermalCarry(base)
        ||!finiteThermalCarry(proposedSpecificHeat)))
        return {false,false,0.0f};
    if (proposedSpecificHeat==0.0f) return {true,false,0.0f};

    GpuReal accepted=proposedSpecificHeat;
    if constexpr (LimitAcceptedHeat)
    {


        const GpuReal minimum=caloric.enthalpy(GpuReal(minimumTemperature));
        const GpuReal maximum=caloric.enthalpy(GpuReal(maximumTemperature));
        if (!TerminalPublication && (!finiteThermalCarry(minimum)||!finiteThermalCarry(maximum)))
            return {false,false,0.0f};
        const GpuReal lowerBound=minimum-base;
        const GpuReal upperBound=maximum-base;
        const bool originalState = minimum<=maximum
            && base>=minimum && base<=maximum;
        const GpuReal lower=originalState ? lowerBound : (lowerBound<0.0f?lowerBound:0.0f);
        const GpuReal upper=originalState ? upperBound : (upperBound>0.0f?upperBound:0.0f);
        accepted=proposedSpecificHeat<lower ? lower
            : (proposedSpecificHeat>upper ? upper : proposedSpecificHeat);
    }
    const GpuReal target=base+accepted;
    const GpuReal candidateTemperature=caloric.temperature(target);
    if (!TerminalPublication && (!finiteThermalCarry(candidateTemperature))) return {false,false,0.0f};
    Storage published=Storage(candidateTemperature);
    if (published<minimumTemperature) published=minimumTemperature;
    if (published>maximumTemperature) published=maximumTemperature;
    const GpuReal publishedBase=caloric.enthalpy(GpuReal(published));

    const GpuReal actual=publishedBase-base;
    if (!TerminalPublication && (!finiteThermalCarry(publishedBase)
        ||!finiteThermalCarry(actual))) return {false,false,0.0f};
    state.temperature=published;
    return {finiteThermalCarry(actual),accepted!=proposedSpecificHeat,actual};
}

template<class Storage,class Caloric>
UGKWP_THERMAL_CARRY_HD inline ParticleThermalPublication publishParticleThermalHeat
(
    ParticleThermalCarry<Storage>& state,
    const GpuReal proposedSpecificHeat,
    const Storage minimumTemperature,
    const Storage maximumTemperature,
    const Caloric& caloric
)
{
    return publishParticleThermalHeatImpl<true>
        (state,proposedSpecificHeat,minimumTemperature,maximumTemperature,caloric);
}
}
#undef UGKWP_THERMAL_CARRY_HD

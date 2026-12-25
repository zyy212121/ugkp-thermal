#pragma once
#include "GpuPrecisionTypes.H"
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
    GpuReal specificEnthalpyResidual=0;
};
struct ParticleThermalPublication
{
    bool valid;
    bool limited;
    GpuReal acceptedSpecificHeat;
};
UGKWP_THERMAL_CARRY_HD inline bool finiteThermalCarry(const GpuReal x)
{
    return x==x && x<=GPU_REAL_MAX && x>=-GPU_REAL_MAX;
}

template<class Storage,class Caloric>
UGKWP_THERMAL_CARRY_HD inline GpuReal effectiveParticleEnthalpy
(const ParticleThermalCarry<Storage>& state,const Caloric& caloric)
{
    return caloric.enthalpy(GpuReal(state.temperature))+state.specificEnthalpyResidual;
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
    const GpuReal prior=sizeof(GpuReal)==sizeof(float)?state.specificEnthalpyResidual:GpuReal(0);

    if (!TerminalPublication && (!finiteThermalCarry(base)
        ||!finiteThermalCarry(proposedSpecificHeat)||!finiteThermalCarry(prior)))
        return {false,false,0.0f};
    if (proposedSpecificHeat==0.0f) return {true,false,0.0f};

    GpuReal accepted=proposedSpecificHeat;
    if constexpr (LimitAcceptedHeat)
    {


        const GpuReal minimum=caloric.enthalpy(GpuReal(minimumTemperature));
        const GpuReal maximum=caloric.enthalpy(GpuReal(maximumTemperature));
        if (!TerminalPublication && (!finiteThermalCarry(minimum)||!finiteThermalCarry(maximum)))
            return {false,false,0.0f};
        const GpuReal lowerBound=(minimum-base)-prior;
        const GpuReal upperBound=(maximum-base)-prior;
        const bool originalState = minimum<=maximum
            && lowerBound<=0 && upperBound>=0;
        const GpuReal lower=originalState ? lowerBound : (lowerBound<0.0f?lowerBound:0.0f);
        const GpuReal upper=originalState ? upperBound : (upperBound>0.0f?upperBound:0.0f);
        accepted=proposedSpecificHeat<lower ? lower
            : (proposedSpecificHeat>upper ? upper : proposedSpecificHeat);
    }
    const GpuReal increment=prior+accepted;
    const GpuReal target=base+increment;
    if constexpr(sizeof(GpuReal)==sizeof(float)){
        if(target==base && state.temperature>=minimumTemperature && state.temperature<=maximumTemperature){
            state.specificEnthalpyResidual=increment;
            return {true,accepted!=proposedSpecificHeat,increment-prior};
        }
    }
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
    if constexpr(sizeof(GpuReal)==sizeof(float)){
        const GpuReal next=std::fabs(accepted)>=std::fabs(prior)
            ? (accepted-actual)+prior : (prior-actual)+accepted;
        state.specificEnthalpyResidual=next;
        const GpuReal delivered=actual+(next-prior);
        return {finiteThermalCarry(delivered),accepted!=proposedSpecificHeat,delivered};
    }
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

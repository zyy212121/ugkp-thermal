#pragma once
#include "ColdWallEnthalpyDatum.H"
#include "GpuColdWall1DHandles.cuh"
#include "../GpuParticleCaloric.H"

namespace ugkp {

template<class State,class=void> struct HasParticleEnthalpyResidual : std::false_type {};
template<class State> struct HasParticleEnthalpyResidual<State,
    std::void_t<decltype(State::pThermalEnthalpyResidual)>> : std::true_type {};

template<class State, class Real>
__device__ inline void beginColdWallEnthalpy(State& s, int i, Real temperature, Real nodeEnthalpy)
{
    if constexpr (Foam::gpuWall::HasColdEnthalpyDatum<State>::value)
    {
        auto& datum = s.pColdEnthalpyDatum[Foam::gpuWall::coldWallSlot(s,i)];
        Real residual = Real(0);
        if constexpr (HasParticleEnthalpyResidual<State>::value && sizeof(GpuReal)==sizeof(float)){
            residual=s.pThermalEnthalpyResidual[i];
            s.pThermalEnthalpyResidual[i]=0;
        }
        Foam::gpuWall::setColdProfileRemainder(s,i,residual);
        datum = transferCaloricDatum(Real(datum), Real(ugkwp::ParticleCaloric{}.enthalpy(temperature)),
            nodeEnthalpy, Real(0));
    }
}

template<class State>
__device__ inline void resetColdWallEnthalpyDatum(State& s, int i)
{
    Foam::gpuWall::setColdProfileRemainder(s,i,0);
    if constexpr (Foam::gpuWall::HasColdEnthalpyDatum<State>::value)
        if (s.pColdEnthalpyDatum && Foam::gpuWall::coldWallSlot(s,i)>=0)
            s.pColdEnthalpyDatum[Foam::gpuWall::coldWallSlot(s,i)] = 0;
}

template<class State, class Real>
__device__ inline void finishColdWallEnthalpy(State& s, int i, bool atRest, Real extraKineticHeat)
{
    if constexpr (Foam::gpuWall::HasColdEnthalpyDatum<State>::value)
    {
        const int slot = Foam::gpuWall::coldWallSlot(s,i);
        const auto* nodes = s.pColdNodeSpecificEnthalpy + 8*slot;
        // Pairwise mean also used by the eight-lane contact solve.
        const Real a = Real(.125)*nodes[0] + Real(.125)*nodes[4];
        const Real b = Real(.125)*nodes[1] + Real(.125)*nodes[5];
        const Real c = Real(.125)*nodes[2] + Real(.125)*nodes[6];
        const Real d = Real(.125)*nodes[3] + Real(.125)*nodes[7];
        const Real h = (a+c) + (b+d);
        const Real remainder=Foam::gpuWall::coldProfileRemainder<Real>(s,i);
        const Real heat = atRest ? extraKineticHeat : Real(0);
        const auto& p = s.coldWallSolidificationParameters;
        ugkwp::ParticleCaloric phase;
        phase.meltingTemperature=p.meltingTemperatureK;
        phase.mushyRange=p.mushyRangeK;
        phase.latentHeat=p.latentHeatJkg;
        phase.solidCp=p.solidSpecificHeatJkgK;
        // A frozen parcel can cool below its incident free-enthalpy datum.
        // Invert the phase law in its own coordinates before changing datum.
        Real residual=remainder;
        if constexpr (HasParticleEnthalpyResidual<State>::value && sizeof(GpuReal)==sizeof(float)){
            for(int n=0;n<8;++n)residual+=(Real(nodes[n])-h)*Real(.125);
        }
        const Real temperature=phase.temperature(h+(heat+residual));
        const Real freeH=ugkwp::ParticleCaloric{}.enthalpy(temperature);
        if constexpr (HasParticleEnthalpyResidual<State>::value && sizeof(GpuReal)==sizeof(float)){
            s.pThermalEnthalpyResidual[i]=((h-freeH)+heat)+residual;
        }else{
            auto& datum=s.pColdEnthalpyDatum[slot];
            datum=transferCaloricDatum(Real(datum),h,freeH,heat+remainder);
        }
        Foam::gpuWall::setColdProfileRemainder(s,i,Real(0));
        s.pT[i]=temperature;
    }
    else if (atRest)
    {
        // Historical backends with their original particle layout.
        publishFrozenReleaseEnergy(s,i,frozenReleaseNodeEnthalpy(s,i)+extraKineticHeat);
    }
}
}

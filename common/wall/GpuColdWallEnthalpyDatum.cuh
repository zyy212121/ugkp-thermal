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
        if constexpr (HasParticleEnthalpyResidual<State>::value)
            residual = s.pThermalEnthalpyResidual[i];
        Foam::gpuWall::setColdProfileRemainder(s,i,Real(0));
        datum = transferCaloricDatum(Real(datum), Real(ugkwp::ParticleCaloric{}.enthalpy(temperature)),
            nodeEnthalpy, residual);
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
        const Real x=s.puxOld[i], y=s.puyOld[i], z=s.puzOld[i];
        const Real heat = atRest ? Real(.5)*(x*x+y*y+z*z)+extraKineticHeat : Real(0);
        const auto& p = s.coldWallSolidificationParameters;
        ugkwp::ParticleCaloric phase;
        phase.phaseChange=true;
        phase.meltingTemperature=p.meltingTemperatureK;
        phase.mushyRange=p.mushyRangeK;
        phase.latentHeat=p.latentHeatJkg;
        phase.solidCp=p.solidSpecificHeatJkgK;
        // A frozen parcel can cool below its incident free-enthalpy datum.
        // Invert the phase law in its own coordinates before changing datum.
        const Real temperature = phase.temperature((h+remainder)+heat);
        auto& datum = s.pColdEnthalpyDatum[slot];
        datum = transferCaloricDatum(Real(datum), h, Real(ugkwp::ParticleCaloric{}.enthalpy(temperature)), heat+remainder);
        Foam::gpuWall::setColdProfileRemainder(s,i,Real(0));
        s.pT[i] = temperature;
        if constexpr (HasParticleEnthalpyResidual<State>::value) s.pThermalEnthalpyResidual[i]=0;
    }
    else if (atRest)
    {
        // Historical backends with their original particle layout.
        publishFrozenReleaseEnergy(s,i,frozenReleaseSpecificEnergy(s,i,8)+extraKineticHeat,true);
    }
}
}

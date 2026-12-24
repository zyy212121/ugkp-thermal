#pragma once

// Only the transient parcel drivers include this adapter. Keep their existing
// gravity and particle graphs between the two chemical half steps. CHMT calls
// the same stages directly with its moving-volume policy.
template<class TrialPolicy,class State>
int advanceParcelGasTransport(State* state,GasHostPolicy::Time dt,GasHostPolicy::Time time)
{
    if (state->gasSpecies.mode==ugkwp::GasMode::MixtureChemistry)
        return advancePreparedGasTransport<TrialPolicy>(state,dt,time);
    return advanceGasFluxScheduled(state,dt,time);
}

template<class TrialPolicy,class State>
int finishParcelGasTransport(State* state,GasHostPolicy::Time dt,GasHostPolicy::Time end)
{
    if (state->gasSpecies.mode==ugkwp::GasMode::MixtureChemistry
        && finaliseGasTrialSources<TrialPolicy>(state,dt))return 1;
    return finaliseGasBoundaryStage(state,dt,end);
}

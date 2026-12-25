#pragma once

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

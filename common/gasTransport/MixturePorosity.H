#pragma once
#include "GasStateView.H"


template<class State,class Real>
UGKWP_GAS_HD inline void scaleMixturePorositySpecies(State& s,int c,Real scale)
{
    if(ugkwp::mixtureGasActive(s)){
        auto* partial=s.gasSpecies.rho+c;
        ugkwp::rescaleSpeciesInventory<ugkwp::GasStateTraits<State>::speciesCount>(
            s.rho[c],s.rho[c]*scale,partial,s.nCells,partial,s.nCells,[=](Real value){return value*scale;});
    }
}

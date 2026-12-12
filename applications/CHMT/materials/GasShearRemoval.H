#pragma once
#include "materials/GasShearErosion.H"
#include "materials/MaterialWindowExchange.H"
#include "materials/Reaction.H"

namespace chmt {
// Each donor loses a piece of its original material. Accepted chemistry and pore
// outflow have first claim on that inventory. No new gas species are generated.
CHMT_HD inline bool detachMechanicalMaterial(const SolidQ& q,MaterialWindowCell& exchange,
    Real demand,PhysicalReal& fraction,MechanicalRemoval& removed){
    fraction=0;
    if(demand==0)return true;
    if(!(demand>0)||!finite(demand))return false;
    Real dry=0;
    for(int k=0;k<Nc;++k)dry+=q.condensed[k];
    if(!(dry>0)||!finite(dry))return false;
    Real capacity=1;
    for(int k=0;k<Nc+Ns;++k){
        const auto before=k<Nc?q.condensed[k]:q.pore[k-Nc];
        if(before<=0)continue;
        const Real change=exchange.mass[k].value();
        if(!finite(change))return false;
        if(change<0)capacity=minValue(capacity,maxValue(Real(0),1+change/Real(before)));
    }
    const Real want=demand/dry;
    removed.requested=demand;
    removed.limitedCells=want>=capacity;
    fraction=PhysicalReal(minValue(want,capacity));
    // A fully consumed donor cannot be represented by a fixed-connectivity ALE cell.
    if(fraction>0&&Real(fraction)>=capacity)fraction=std::nextafter(fraction,PhysicalReal(0));
    const SolidQ piece=materialAleFlux(q,PhysicalReal(1),-fraction);
    for(int k=0;k<Nc;++k){
        removed.condensed[k]=piece.condensed[k];
        exchange.mass[k].add(-piece.condensed[k]);
    }
    for(int k=0;k<Ns;++k){
        removed.pore[k]=piece.pore[k];
        exchange.mass[Nc+k].add(-piece.pore[k]);
    }
    exchange.energy.add(-piece.energy);
    removed.energy=piece.energy;
    return finite(piece.energy);
}

inline void debitMechanicalOutflow(Budget& budget,const PhysicsConfig& p,const MechanicalRemoval& lost){
    budget.boundaryMass-=lost.dryMass()+lost.poreMass();
    budget.boundaryEnergy-=lost.energy;
    for(int s=0;s<Ns;++s)budget.boundarySpecies[s]-=lost.pore[s];
    for(int e=0;e<p.nElements;++e){
        Real value=0;
        for(int k=0;k<Nc;++k)value+=lost.condensed[k]*p.condensed[k].element[e];
        for(int s=0;s<Ns;++s)value+=lost.pore[s]*p.species[s].element[e];
        budget.boundaryElements[e]-=value;
    }
}
}

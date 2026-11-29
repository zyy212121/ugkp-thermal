#pragma once
#include "materials/MaterialCaloric.H"
#include <cmath>
#include <limits>

namespace chmt::implicitMaterial {
CHMT_HD inline EnergyReal caloricReference(const MaterialCaloric& law,EnergyReal origin){
    return minValue(maxValue(origin,law.minimumTemperature),law.maximumTemperature);
}

CHMT_HD inline EnergyReal energyAtReference(const SolidQ& state,const PhysicsConfig& physics,EnergyReal temperature){
    EnergyReal energy=0;
    for(int j=0;j<Nc;++j){
        if(state.condensed[j]==0)continue;
        const auto& p=physics.condensed[j];
        const auto specific=std::fma(temperature,std::fma(EnergyReal(.5)*p.cp1,temperature,EnergyReal(p.cp0)),EnergyReal(p.e0));
        energy=std::fma(EnergyReal(state.condensed[j]),specific,energy);
    }
    for(int j=0;j<Ns;++j)if(state.pore[j]>0)
        energy=std::fma(EnergyReal(state.pore[j]),speciesE(physics.species[j],temperature),energy);
    return energy;
}

CHMT_HD inline EnergyReal caloricEnergyChange(const MaterialCaloric& law,EnergyReal origin,
    EnergyReal offset,EnergyReal& capacity){
    const EnergyReal from=caloricReference(law,origin),delta=(origin-from)+offset;
    const EnergyReal to=origin+offset;
    capacity=law.a1+law.a2*to;
    EnergyReal slope=std::fma(law.a2,from+EnergyReal(.5)*delta,EnergyReal(law.a1));
    for(int j=0;j<Ns;++j)if(law.pore[j]>0){
        slope=std::fma(EnergyReal(law.pore[j]),speciesEnergySecant(law.gas[j],from,to),slope);
        capacity=std::fma(EnergyReal(law.pore[j]),speciesCv(law.gas[j],to),capacity);
    }
    return delta*slope;
}

CHMT_HD inline bool recoverCaloricOffset(const MaterialCaloric& law,EnergyReal origin,EnergyReal referenceEnergy,
    EnergyReal energy,int limit,EnergyReal seed,EnergyReal& offset){
    if(!finite(energy)||!finite(referenceEnergy)||!finite(seed))return false;
    const EnergyReal target=energy-referenceEnergy;
    if(target==0){offset=caloricReference(law,origin)-origin;return true;}
    EnergyReal left=law.minimumTemperature-origin,right=law.maximumTemperature-origin;
    offset=minValue(maxValue(seed,left),right);
    for(int i=0;i<limit;++i){
        EnergyReal capacity=0;
        const EnergyReal defect=caloricEnergyChange(law,origin,offset,capacity)-target;
        if(!(capacity>0)||!finite(defect))return false;
        if(defect==0)return true;
        const EnergyReal next=offset-defect/capacity;
        if(next==offset)return true;
        if(offset==left&&defect>0)left=std::nextafter(-origin,EnergyReal(0));
        if(offset==right&&defect<0&&finite(next)&&next>right)right=next;
        if(defect<0)left=offset;else right=offset;
        if(!(left<right))return false;
        if(std::nextafter(left,right)==right){
            EnergyReal cpLeft=0,cpRight=0;
            const auto dl=absValue(caloricEnergyChange(law,origin,left,cpLeft)-target);
            const auto dr=absValue(caloricEnergyChange(law,origin,right,cpRight)-target);
            offset=dl<=dr?left:right;
            return cpLeft>0&&cpRight>0&&finite(dl)&&finite(dr);
        }
        offset=finite(next)&&next>=left&&next<=right?next:left+EnergyReal(.5)*(right-left);
    }
    EnergyReal capacity=0;
    const EnergyReal span=caloricEnergyChange(law,origin,offset,capacity);
    return capacity>0&&finite(span)&&absValue(span-target)<=EnergyReal(2)*std::numeric_limits<EnergyReal>::epsilon()
        *maxValue(absValue(span),absValue(target));
}
}

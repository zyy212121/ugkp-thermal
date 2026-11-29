#pragma once
#include "materials/MaterialCaloric.H"
#include "../../../common/thermal/SolidEnergyBalance.H"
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
    return ugkp::thermal::energyBalance::storageChange(delta,slope);
}

CHMT_HD inline bool caloricOffsetResidual(const MaterialCaloric& law,EnergyReal origin,EnergyReal offset,
    EnergyReal target,EnergyReal& residual,EnergyReal& capacity){
    const EnergyReal temperature=origin+offset;
    if(!finite(temperature)||temperature<=0)return false;
    residual=caloricEnergyChange(law,origin,offset,capacity)-target;
    return finite(residual)&&finite(capacity)&&capacity>0;
}

CHMT_HD inline bool recoverCaloricOffset(const MaterialCaloric& law,EnergyReal origin,EnergyReal referenceEnergy,
    EnergyReal energy,const PhysicsConfig& physics,int cell,EnergyReal seed,EnergyReal& offset){
    if(!finite(origin)||origin<=0||!finite(energy)||!finite(referenceEnergy)||!finite(seed))return false;
    const EnergyReal target=energy-referenceEnergy;
    if(!finite(target))return false;
    EnergyReal left=law.minimumTemperature-origin,right=law.maximumTemperature-origin;
    offset=target==0?caloricReference(law,origin)-origin:minValue(maxValue(seed,left),right);
    EnergyReal residual=0,capacity=0;
    for(int i=0;;++i){
        if(!caloricOffsetResidual(law,origin,offset,target,residual,capacity))return false;
        if(residual==0)return true;
        if(i>=physics.numerics.thermoMaximumIterations)break;
        const EnergyReal next=offset-residual/capacity;
        if(next==offset)break;
        if(offset==left&&residual>0)left=std::nextafter(-origin,EnergyReal(0));
        if(offset==right&&residual<0&&finite(next)&&next>right)right=next;
        if(residual<0)left=offset;else right=offset;
        if(!(left<right))return false;
        if(std::nextafter(left,right)==right){
            const EnergyReal other=residual<0?right:left;
            EnergyReal otherResidual=0,otherCapacity=0;
            if(!caloricOffsetResidual(law,origin,other,target,otherResidual,otherCapacity))return false;
            const auto here=absValue(residual),there=absValue(otherResidual);
            if(there<here||(there==here&&other==left)){
                offset=other;residual=otherResidual;capacity=otherCapacity;
            }
            break;
        }
        offset=finite(next)&&next>=left&&next<=right?next:left+EnergyReal(.5)*(right-left);
    }

    const EnergyReal temperature=origin+offset;
    const EnergyReal temperatureGoal=materialInversionTemperatureTolerance(physics.tolerances,temperature);
    EnergyReal energyGoal=materialInversionEnergyTolerance(physics.tolerances,energy);
    if(capacity<=1||temperatureGoal<std::numeric_limits<EnergyReal>::max()/capacity)
        energyGoal=minValue(energyGoal,capacity*temperatureGoal);
    if(absValue(residual)>energyGoal){
        using namespace ugkp::diagnostics;
        recordWarning(physics.diagnostics,makeRecord(Code::AccuracyResidual,38529,38,0,EntityKind::Cell,cell,-1,
            residual,energyGoal,temperature,Quantity::InternalEnergy));
    }
    return true;
}
}

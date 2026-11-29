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

using CaloricOffset=ugkp::gpu::CompensatedValue<EnergyReal>;

CHMT_HD inline CaloricOffset caloricEnergySpan(const MaterialCaloric& law,EnergyReal origin,
    CaloricOffset offset,EnergyReal& capacity){
    const EnergyReal from=caloricReference(law,origin);
    auto delta=CaloricOffset{origin,0}.shifted(-from);delta.add(offset);
    const EnergyReal to=offset.shifted(origin).high;
    capacity=law.a1+law.a2*to;
    CaloricOffset midpoint{from,0};midpoint.addProduct(EnergyReal(.5),delta);
    EnergyReal slope=std::fma(law.a2,midpoint.high,EnergyReal(law.a1));
    for(int j=0;j<Ns;++j)if(law.pore[j]>0){
        slope=std::fma(EnergyReal(law.pore[j]),speciesEnergySecant(law.gas[j],from,to),slope);
        capacity=std::fma(EnergyReal(law.pore[j]),speciesCv(law.gas[j],to),capacity);
    }
    return ugkp::thermal::energyBalance::storageChange(delta,slope);
}

CHMT_HD inline EnergyReal caloricEnergyChange(const MaterialCaloric& law,EnergyReal origin,
    EnergyReal offset,EnergyReal& capacity){
    return caloricEnergySpan(law,origin,{offset,0},capacity).high;
}

CHMT_HD inline bool caloricOffsetResidual(const MaterialCaloric& law,EnergyReal origin,CaloricOffset offset,
    CaloricOffset target,EnergyReal& residual,EnergyReal& capacity){
    const EnergyReal temperature=offset.shifted(origin).high;
    if(!finite(temperature)||temperature<=0)return false;
    residual=caloricEnergySpan(law,origin,offset,capacity).minus(target).high;
    return finite(residual)&&finite(capacity)&&capacity>0;
}

CHMT_HD inline bool recoverCaloricOffset(const MaterialCaloric& law,EnergyReal origin,EnergyReal referenceEnergy,
    EnergyReal energy,const PhysicsConfig& physics,int cell,CaloricOffset seed,CaloricOffset& offset){
    if(!finite(origin)||origin<=0||!finite(energy)||!finite(referenceEnergy)||!finite(seed.high)||!finite(seed.low))return false;
    const auto target=CaloricOffset{energy,0}.shifted(-referenceEnergy);
    if(!finite(target.high))return false;
    auto left=CaloricOffset{law.minimumTemperature,0}.shifted(-origin);
    auto right=CaloricOffset{law.maximumTemperature,0}.shifted(-origin);
    offset=target.high==0?CaloricOffset{caloricReference(law,origin),0}.shifted(-origin)
        :(seed.less(left)?left:(right.less(seed)?right:seed));
    EnergyReal residual=0,capacity=0;
    for(int i=0;;++i){
        if(!caloricOffsetResidual(law,origin,offset,target,residual,capacity))return false;
        if(residual==0)return true;
        if(i>=physics.numerics.thermoMaximumIterations)break;
        auto next=offset.shifted(-residual/capacity);
        const auto same=[](CaloricOffset a,CaloricOffset b){return a.high==b.high&&a.low==b.low;};
        if(same(next,offset))break;
        if(same(offset,left)&&residual>0)left={std::nextafter(-origin,EnergyReal(0)),0};
        if(same(offset,right)&&residual<0&&finite(next.high)&&right.less(next))right=next;
        if(residual<0)left=offset;else right=offset;
        if(!left.less(right))return false;
        if(!finite(next.high)||next.less(left)||right.less(next)){
            next=left;next.addProduct(EnergyReal(.5),right.minus(left));
            if(same(next,left)||same(next,right)){
                const auto other=residual<0?right:left;
                EnergyReal otherResidual=0,otherCapacity=0;
                if(!caloricOffsetResidual(law,origin,other,target,otherResidual,otherCapacity))return false;
                if(absValue(otherResidual)<absValue(residual)){
                    offset=other;residual=otherResidual;capacity=otherCapacity;
                }
                break;
            }
        }
        offset=next;
    }

    const EnergyReal temperature=offset.shifted(origin).high;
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

CHMT_HD inline bool recoverCaloricOffset(const MaterialCaloric& law,EnergyReal origin,EnergyReal referenceEnergy,
    EnergyReal energy,const PhysicsConfig& physics,int cell,EnergyReal seed,EnergyReal& offset){
    CaloricOffset recovered;
    const bool valid=recoverCaloricOffset(law,origin,referenceEnergy,energy,physics,cell,{seed,0},recovered);
    offset=recovered.high;return valid;
}
}

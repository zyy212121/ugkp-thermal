#pragma once
#include "core/Configuration.H"
#include "materials/GasThermoAdapter.H"
#include "../../../common/gpu/CompensatedArithmetic.H"

namespace chmt {

using MaterialTemperature=ugkp::gpu::CompensatedValue<EnergyReal>;

// Integrated heat capacity of the cell inventory. Keep extensive products
// before cancellation between the energy reference and the sensible energy.
struct SolidEndpointEnergy {
    using Pair=MaterialTemperature;
    static constexpr bool keepLow=true;
    Pair constant{},linear{},slope{};
    const PhysicsConfig& physics;
    const SolidQ& state;
    bool hasNasa=false;

    CHMT_HD SolidEndpointEnergy(const PhysicsConfig& model,const SolidQ& inventory)
        :physics(model),state(inventory){}

    CHMT_HD void addCondensed(EnergyReal mass,const CondensedThermo& table) {
        constant.addProduct(mass,table.e0);
        linear.addProduct(mass,table.cp0);
        slope.addProduct(mass,table.cp1);
    }
    CHMT_HD static EnergyReal gasConstant(const SpeciesThermo& table) {
        // Use the same molar mass and scalar gas constant as GasThermoAdapter.
        const EnergyReal ru=ugkwp::universalGasConstant<EnergyReal>();
        return ru/(ru/EnergyReal(table.R));
    }
    CHMT_HD void addPore(EnergyReal mass,const SpeciesThermo& table) {
        if(table.model==ugkwp::SpeciesThermoModel::NASA7){hasNasa=true;return;}
        constant.addProduct(mass,table.e0);
        linear.addProduct(mass,Pair{table.cp0,0}.shifted(-gasConstant(table)));
        slope.addProduct(mass,table.cp1);
    }
    CHMT_HD bool affineRoot(EnergyReal target,Pair& root) const {
        if(hasNasa||slope.high!=0||slope.low!=0||!(linear.high>0))return false;
        root=Pair{target,0}.minus(constant).dividedBy(linear);
        return finite(root.high)&&root.high>0;
    }
    CHMT_HD ugkwp::ThermoStatus evaluate(Pair t,EnergyReal target,bool,
        EnergyReal& value,EnergyReal& residual,EnergyReal& capacity) const {
        using Status=ugkwp::ThermoStatus;
        if(!finite(t.high)||!finite(t.low))return Status::NonFiniteInput;
        if(!(t.high>0))return Status::TemperatureOutOfRange;
        auto derivative=slope.times(t);
        auto secant=derivative.times(EnergyReal(.5));
        secant.add(linear);derivative.add(linear);
        auto energy=secant.times(t);
        energy.add(constant);
        if(hasNasa)for(int i=0;i<Ns;++i){
            const auto& table=physics.species[i];
            if(state.pore[i]==0||table.model!=ugkwp::SpeciesThermoModel::NASA7)continue;
            const auto* c=table.nasa7+(Pair{table.Tmid,0}.less(t)?7:0);
            Pair cv{c[4],0},integral=cv.dividedBy({5,0});
            for(int j=3;j>=0;--j){
                // e=h-R*T, including the branch-specific enthalpy constant.
                const auto coefficient=Pair{c[j],0}.shifted(j==0?EnergyReal(-1):EnergyReal(0));
                cv=cv.times(t);cv.add(coefficient);
                integral=integral.times(t);integral.add(coefficient.dividedBy({EnergyReal(j+1),0}));
            }
            const auto weight=Pair{EnergyReal(state.pore[i]),0}.times(gasConstant(table));
            energy.add(integral.times(t).shifted(c[5]).times(weight));
            derivative.add(cv.times(weight));
        }
        value=energy.high;capacity=derivative.high;
        residual=energy.shifted(-target).high;
        if(!finite(value)||!finite(residual)||!finite(capacity))return Status::NonFiniteInput;
        return capacity>0?Status::Success:Status::NonPositiveHeatCapacity;
    }
};

}

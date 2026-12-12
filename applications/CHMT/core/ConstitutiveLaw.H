#pragma once
#include "core/Types.H"

namespace chmt {
struct MaterialFields {Real temperature,conversion,permeability,conductivity,porePressure;};

// Two retained constituents share a control volume. All coefficients are
// ratios relative to virgin material unless units are indicated.
struct ConstitutiveLaw {
    int virgin=-1,carbon=-1;
    Real charYield=1,charPermeabilityRatio=1,charModulusRatio=1,charExpansionRatio=1;
    Real volumetricShrinkage=0,biotCoefficient=0,referencePorePressure=0;
    Real modulusTemperatureCoefficient=0,conductivityTemperatureCoefficient=0;
    Real charShearStrengthRatio=1;
    CHMT_HD bool enabled()const{return virgin>=0;}
    CHMT_HD bool variableStiffness()const{return charModulusRatio!=1||modulusTemperatureCoefficient!=0;}
    CHMT_HD bool variablePermeability()const{return charPermeabilityRatio!=1;}
};

// Char mass converted back to parent mass. Invariant to proportional removal
// or dilution. Extensive reaction progress is not a fraction of retained solid.
CHMT_HD inline Real conversion(const ConstitutiveLaw& law,const SolidQ& q){
    if(!law.enabled())return 0;
    const Real product=q.condensed[law.carbon];
    const Real equivalent=product+law.charYield*Real(q.condensed[law.virgin]);
    return equivalent>0?product/equivalent:0;
}
CHMT_HD inline Real mixtureRatio(Real ratio,Real x){
    return (1-x)+x*ratio;
}
CHMT_HD inline Real volumetricEigenstrain(const ConstitutiveLaw& law,Real x,Real deltaT,Real beta){
    return beta*mixtureRatio(law.charExpansionRatio,x)*deltaT-law.volumetricShrinkage*x;
}
CHMT_HD inline Real modulusRatio(const ConstitutiveLaw& law,Real x,Real deltaT){
    Real r=mixtureRatio(law.charModulusRatio,x);
    return law.modulusTemperatureCoefficient==0?r:r*::exp(-law.modulusTemperatureCoefficient*deltaT);
}
CHMT_HD inline Real poreStress(const ConstitutiveLaw& law,Real pressure){
    return law.biotCoefficient*(pressure-law.referencePorePressure);
}
CHMT_HD inline Real shearStrengthRatio(const ConstitutiveLaw& law,const SolidQ& q){
    return law.charShearStrengthRatio==1?1:mixtureRatio(law.charShearStrengthRatio,conversion(law,q));
}
CHMT_HD inline Real permeabilityRatio(const ConstitutiveLaw& law,const SolidQ& q){
    return law.variablePermeability()?mixtureRatio(law.charPermeabilityRatio,conversion(law,q)):1;
}
CHMT_HD inline Real thermalConductivityRatio(const ConstitutiveLaw& law,Real deltaT){
    return law.conductivityTemperatureCoefficient==0?1: ::exp(law.conductivityTemperatureCoefficient*deltaT);
}
}

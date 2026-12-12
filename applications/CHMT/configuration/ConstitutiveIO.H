#pragma once
#include "configuration/InputValues.H"
#include "core/Configuration.H"
namespace chmt::io {
inline void readConstitutive(const Foam::dictionary& d,ModelConfig& model){
    auto& law=model.physics.constitutive;
    const auto virgin=text(d,"virgin"),carbon=text(d,"char");
    for(int i=0;i<Nc;++i){
        if(model.condensedNames[i]==virgin)law.virgin=i;
        if(model.condensedNames[i]==carbon)law.carbon=i;
    }
    require(law.enabled()&&law.carbon>=0&&law.virgin!=law.carbon,
        "material.constitutive requires distinct virgin and char entries in condensedNames");
    law.charYield=readNumber(d,"charYield");
    auto ratio=[&](const char* key){
        const auto v=readNumber(d,key,1);
        require(finite(v)&&v>0&&finite(PhysicalReal(v))&&PhysicalReal(v)>0,
            std::string("material.constitutive requires a positive representable ")+key);
        return v;
    };
    law.charPermeabilityRatio=ratio("charPermeabilityRatio");
    law.charShearStrengthRatio=ratio("charShearStrengthRatio");
    law.charModulusRatio=ratio("charModulusRatio");
    law.charExpansionRatio=readNumber(d,"charExpansionRatio",1);
    law.volumetricShrinkage=readNumber(d,"volumetricShrinkage",0);
    law.modulusTemperatureCoefficient=readNumber(d,"modulusTemperatureCoefficient",0);
    law.conductivityTemperatureCoefficient=readNumber(d,"conductivityTemperatureCoefficient",0);
    law.biotCoefficient=readNumber(d,"biotCoefficient",0);
    law.referencePorePressure=readNumber(d,"referencePorePressure",0);
    require(law.charYield>0&&law.charYield<=1&&law.volumetricShrinkage>=0&&law.volumetricShrinkage<1
        &&law.biotCoefficient>=0&&law.biotCoefficient<=1&&finite(law.referencePorePressure)&&law.referencePorePressure>=0
        &&finite(law.charExpansionRatio)&&finite(law.modulusTemperatureCoefficient)&&finite(law.conductivityTemperatureCoefficient),
        "invalid constitutive input: charYield (0,1], volumetricShrinkage [0,1), biotCoefficient [0,1], referencePorePressure >= 0 Pa");
    if(model.physics.permeability>0){
        const auto k=PhysicalReal(model.physics.permeability*law.charPermeabilityRatio);
        require(k>0&&finite(k),"char permeability cannot be represented at selected precision");
    }
}
}

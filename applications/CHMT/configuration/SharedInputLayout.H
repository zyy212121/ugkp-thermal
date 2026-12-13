#pragma once
#include "configuration/InputValues.H"
#include "FoamMomentumTransportInput.H"
#include <cmath>
#include <cstdint>
namespace chmt { namespace io {


using ugkp::solverControls::regionalInputObject;

inline void normalizeParticleInput(Foam::dictionary& input) {
    if(input.found("gpuResidentRandomSeed")){
        Foam::token value(input.lookup("gpuResidentRandomSeed"));
        if(value.isLabel()||value.isScalar()){
            const double number=value.isLabel()?double(value.labelToken()):double(value.scalarToken());
            require(std::isfinite(number)&&number>=0&&number<18446744073709551616.0&&std::floor(number)==number,
                "gpuResidentRandomSeed must contain a nonnegative integer within uint64 range");
            input.set("gpuResidentRandomSeed",Foam::string(std::to_string(static_cast<std::uint64_t>(number))));
        }
    }
    const auto number=[&](const char* current,const char* previous){
        if(!input.found(current)&&input.found(previous))input.set(current,readNumber(input,previous));
    };
    const auto boolean=[&](const char* current,const char* previous){
        if(!input.found(current)&&input.found(previous))input.set(current,Foam::Switch(flag(input,previous)));
    };
    number("collisionalRestitution","gpuResidentCollisionalRestitution");
    number("pressureKickFraction","gpuResidentPressureKickFraction");
    number("packingFraction","gpuResidentPackingFraction");
    boolean("collisionalPressure","gpuResidentCollisionalPressure");
    boolean("packingPressure","gpuResidentJammingPressure");
}
}}

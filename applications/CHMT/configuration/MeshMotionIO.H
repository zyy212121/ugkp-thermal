#pragma once
#include "configuration/InputValues.H"
#include "core/MeshMotionPolicy.H"

namespace chmt::io {
inline void readGasShear(const Foam::dictionary& d,GasShearLaw& law){
    law.criticalStress=readPhysical(d,"criticalShearStress");
    law.rate=readPhysical(d,"erosionRate");
    law.exponent=readPhysical(d,"exponent",1);
    require(finite(law.criticalStress)&&law.criticalStress>0&&finite(law.rate)&&law.rate>0
        &&finite(law.exponent)&&law.exponent>0,
        "gasShear requires positive criticalShearStress [Pa], erosionRate [kg/m2/s] and exponent");
    if(!d.found("thermalWeakening"))return;
    const auto& weak=d.subDict("thermalWeakening");
    law.onset=readPhysical(weak,"startTemperature");
    const auto end=readPhysical(weak,"endTemperature");
    const auto residual=readPhysical(weak,"residualStrengthFraction");
    require(finite(law.onset)&&law.onset>0&&finite(end)&&end>law.onset
        &&finite(residual)&&residual>0&&residual<=1,
        "thermalWeakening requires 0 < startTemperature < endTemperature [K] and residualStrengthFraction in (0,1]");
    law.strengthLoss=PhysicalReal(1)-residual;
    law.inverseSpan=PhysicalReal(1)/(end-law.onset);
    require(finite(law.inverseSpan)&&law.criticalStress*(PhysicalReal(1)-law.strengthLoss)>0,
        "gasShear weakening range is not representable at the selected precision");
}
inline void readMeshMotion(const Foam::dictionary& d,MeshMotionConfig& motion) {
    const auto policy=text(d,"policy");
    const bool coupled=policy=="CoupledRecessionThermalExpansion";
    if(coupled || policy=="ThermalExpansion") {
        require(d.found("volumetricExpansionCoefficient"),"thermal expansion requires volumetricExpansionCoefficient [1/K]");
        motion.volumetricExpansionCoefficient=readNumber(d,"volumetricExpansionCoefficient",0);
        motion.referenceTemperature=readNumber(d,"referenceTemperature",298.15);
        if(coupled) motion.policy=motion.volumetricExpansionCoefficient==0 && !d.found("solidMechanics") ?
            MeshMotionPolicy::CoupledRecession : MeshMotionPolicy::CoupledRecessionThermalExpansion;
        else motion.policy=motion.volumetricExpansionCoefficient==0 && !d.found("solidMechanics") ?
            MeshMotionPolicy::Static : MeshMotionPolicy::ThermalExpansion;
    } else {
        motion.policy=policy=="Static" ? MeshMotionPolicy::Static :
            policy=="CoupledRecession" ? MeshMotionPolicy::CoupledRecession : MeshMotionPolicy::PrescribedSinusoidal;
    }
    motion.gasShear={};
    if(hasSurfaceRecession(motion.policy)&&d.found("recession")){
        const auto& recession=d.subDict("recession");
        if(recession.found("gasShear"))readGasShear(recession.subDict("gasShear"),motion.gasShear);
    }
    motion.amplitude=readVector(d,"amplitude");
    motion.spatialWaveNumber=readVector(d,"spatialWaveNumber");
    motion.spatialOrigin=readVector(d,"spatialOrigin");
    motion.angularFrequency=readNumber(d,"angularFrequency",0);
    motion.timeOrigin=readNumber(d,"timeOrigin",0);
}
}

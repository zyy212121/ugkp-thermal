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
inline void readParticleErosion(const Foam::dictionary& d,ugkp::thermal::ParticleErosionLaw& e){
    using Model=ugkp::thermal::ParticleErosionModel;
    const auto model=text(d,"model","cuttingDeformation");
    require(model=="cuttingDeformation"||model=="Oka",
        "particleErosion model must be cuttingDeformation or Oka");
    e.model=model=="Oka"?Model::Oka:Model::cuttingDeformation;
    e.referenceYield=readNumber(d,"referenceYield");
    e.referenceSpeed=readNumber(d,"referenceSpeed");
    e.referenceDiameter=readNumber(d,"referenceDiameter");
    e.velocityExponent=readNumber(d,"velocityExponent",e.velocityExponent);
    e.diameterExponent=readNumber(d,"diameterExponent",e.diameterExponent);
    require(finite(e.referenceYield)&&e.referenceYield>0&&finite(e.referenceSpeed)&&e.referenceSpeed>0
        &&finite(e.referenceDiameter)&&e.referenceDiameter>0&&finite(e.diameterExponent)
        &&finite(e.velocityExponent)&&e.velocityExponent>0,
        "particleErosion requires positive referenceYield [kg/kg], referenceSpeed [m/s], "
        "referenceDiameter [m], velocityExponent and finite diameterExponent");
    if(e.model==Model::cuttingDeformation){
        require(!d.found("hardnessGPa")&&!d.found("angleExponent1")&&!d.found("angleExponent2"),
            "particleErosion hardnessGPa and angleExponent1/2 require model Oka");
        e.cuttingVelocityExponent=readNumber(d,"cuttingVelocityExponent",e.cuttingVelocityExponent);
        e.yieldRatio30=readNumber(d,"yieldRatio30",e.yieldRatio30);
        require(finite(e.cuttingVelocityExponent)&&e.cuttingVelocityExponent>0
            &&finite(e.yieldRatio30)&&e.yieldRatio30>=0.25,
            "particleErosion requires cuttingVelocityExponent > 0 and yieldRatio30 >= 0.25");
        return;
    }
    require(!d.found("cuttingVelocityExponent")&&!d.found("yieldRatio30"),
        "particleErosion cuttingVelocityExponent and yieldRatio30 require model cuttingDeformation");
    e.hardnessGPa=readNumber(d,"hardnessGPa",e.hardnessGPa);
    e.angleExponent1=readNumber(d,"angleExponent1",e.angleExponent1);
    e.angleExponent2=readNumber(d,"angleExponent2",e.angleExponent2);
    require(finite(e.hardnessGPa)&&e.hardnessGPa>0&&finite(e.angleExponent1)&&e.angleExponent1>0
        &&finite(e.angleExponent2)&&e.angleExponent2>=0,
        "particleErosion Oka requires positive hardnessGPa, angleExponent1 and nonnegative angleExponent2");
}
inline void readMeshMotion(const Foam::dictionary& d,MeshMotionConfig& motion,bool chemicalStrain=false) {
    const auto policy=text(d,"policy");
    const bool coupled=policy=="CoupledRecessionThermalExpansion";
    if(coupled || policy=="ThermalExpansion") {
        require(d.found("volumetricExpansionCoefficient"),"thermal expansion requires volumetricExpansionCoefficient [1/K]");
        motion.volumetricExpansionCoefficient=readNumber(d,"volumetricExpansionCoefficient",0);
        motion.referenceTemperature=readNumber(d,"referenceTemperature",298.15);
        if(coupled) motion.policy=motion.volumetricExpansionCoefficient==0 && !chemicalStrain && !d.found("solidMechanics") ?
            MeshMotionPolicy::CoupledRecession : MeshMotionPolicy::CoupledRecessionThermalExpansion;
        else motion.policy=motion.volumetricExpansionCoefficient==0 && !chemicalStrain && !d.found("solidMechanics") ?
            MeshMotionPolicy::Static : MeshMotionPolicy::ThermalExpansion;
    } else {
        motion.policy=policy=="Static" ? MeshMotionPolicy::Static :
            policy=="CoupledRecession" ? MeshMotionPolicy::CoupledRecession : MeshMotionPolicy::PrescribedSinusoidal;
    }
    if(!hasThermalExpansion(motion.policy))motion.referenceTemperature=readNumber(d,"referenceTemperature",298.15);
    motion.gasShear={};motion.particleErosion={};
    if(hasSurfaceRecession(motion.policy)&&d.found("recession")){
        const auto& recession=d.subDict("recession");
        if(recession.found("particleErosion"))readParticleErosion(recession.subDict("particleErosion"),motion.particleErosion);
        if(recession.found("gasShear"))readGasShear(recession.subDict("gasShear"),motion.gasShear);
    }
    motion.amplitude=readVector(d,"amplitude");
    motion.spatialWaveNumber=readVector(d,"spatialWaveNumber");
    motion.spatialOrigin=readVector(d,"spatialOrigin");
    motion.angularFrequency=readNumber(d,"angularFrequency",0);
    motion.timeOrigin=readNumber(d,"timeOrigin",0);
}
}

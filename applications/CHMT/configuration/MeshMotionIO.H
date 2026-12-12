#pragma once
#include "configuration/InputValues.H"
#include "core/MeshMotionPolicy.H"

namespace chmt::io {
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
    motion.amplitude=readVector(d,"amplitude");
    motion.spatialWaveNumber=readVector(d,"spatialWaveNumber");
    motion.spatialOrigin=readVector(d,"spatialOrigin");
    motion.angularFrequency=readNumber(d,"angularFrequency",0);
    motion.timeOrigin=readNumber(d,"timeOrigin",0);
}
}

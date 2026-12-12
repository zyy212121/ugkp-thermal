#pragma once
#include "Types.H"

namespace chmt {
// Keep the existing policy values stable in checkpoint identities.
enum class MeshMotionPolicy { Static, CoupledRecession, PrescribedSinusoidal, ThermalExpansion,
    CoupledRecessionThermalExpansion };

CHMT_HD inline bool hasThermalExpansion(MeshMotionPolicy policy) {
    return policy==MeshMotionPolicy::ThermalExpansion || policy==MeshMotionPolicy::CoupledRecessionThermalExpansion;
}

CHMT_HD inline bool hasSurfaceRecession(MeshMotionPolicy policy) {
    return policy==MeshMotionPolicy::CoupledRecession || policy==MeshMotionPolicy::CoupledRecessionThermalExpansion;
}

struct MeshMotionConfig {
    MeshMotionPolicy policy=MeshMotionPolicy::Static;
    Vec3 amplitude{},spatialWaveNumber{},spatialOrigin{};
    Real angularFrequency=0,timeOrigin=0;
    bool elastic=false,gasLoads=false;
    Real volumetricExpansionCoefficient=0,referenceTemperature=298.15;
};
}

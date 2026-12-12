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

// Surface mass loss in kg/(m² s). Zero rate keeps the entire submodel dormant.
struct GasShearLaw {
    PhysicalReal criticalStress=0,rate=0,exponent=1;
    PhysicalReal onset=0,inverseSpan=0,strengthLoss=0;
};

struct MeshMotionConfig {
    GasShearLaw gasShear{};
    MeshMotionPolicy policy=MeshMotionPolicy::Static;
    Vec3 amplitude{},spatialWaveNumber{},spatialOrigin{};
    Real angularFrequency=0,timeOrigin=0;
    bool elastic=false,gasLoads=false;
    Real volumetricExpansionCoefficient=0,referenceTemperature=298.15;
};
}

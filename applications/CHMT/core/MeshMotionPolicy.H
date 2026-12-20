#pragma once
#include "Types.H"
#include "../../../common/wall/ShearDetachmentLaw.H"
#include "../../../common/wall/ParticleImpactErosion.H"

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

// Separate from recession: a bonded particle can be stripped from a fixed wall.
using ugkp::thermal::ShearDetachmentLaw;

struct MeshMotionConfig {
    ugkp::thermal::ParticleErosionLaw particleErosion{};
    ShearDetachmentLaw shearDetachment{};
    CHMT_HD bool hasMechanicalRemoval()const{
        return gasShear.rate>0||particleErosion.referenceYield>0;
    }
    GasShearLaw gasShear{};
    MeshMotionPolicy policy=MeshMotionPolicy::Static;
    Vec3 amplitude{},spatialWaveNumber{},spatialOrigin{};
    Real angularFrequency=0,timeOrigin=0;
    bool elastic=false,gasLoads=false;
    Real volumetricExpansionCoefficient=0,referenceTemperature=298.15;
};
}

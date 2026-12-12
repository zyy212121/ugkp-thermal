#pragma once
#include "core/MeshMotionPolicy.H"
#include <cmath>

namespace chmt {
// The actual gas-face area vector supplies the tangent plane. Use the accepted
// traction (Pa) before applying the threshold. No pressure or advective momentum.
CHMT_HD inline Real shearStageMass(const GasShearLaw& law,PhysicalVec3 traction,PhysicalVec3 sf,
    PhysicalReal area,PhysicalReal temperature,EnergyReal low,Real ledgerDt,PhysicalReal acceptedScale){
    if(!(area>0)||!finite(area)||!finite(acceptedScale)||acceptedScale<0)return -1;
    PhysicalReal critical=law.criticalStress;
    if(law.strengthLoss>0){
        const auto theta=((temperature-law.onset)+PhysicalReal(low))*law.inverseSpan;
        critical*=PhysicalReal(1)-law.strengthLoss*minValue(PhysicalReal(1),maxValue(PhysicalReal(0),theta));
    }
    // |t x S| / |S| gives the tangential traction even for low-Re viscous normal stress.
    const auto shear=mag(cross(traction,sf))*acceptedScale/area;
    if(!finite(shear)||!finite(critical)||!(critical>0))return -1;
    if(shear<=critical)return 0;
    const auto excess=(shear-critical)/critical;
    const auto factor=law.exponent==1?excess:law.exponent==2?excess*excess:std::pow(excess,law.exponent);
    return Real(law.rate)*Real(factor)*Real(area)*ledgerDt;
}

// Low part of the accepted FP32 inventory. Retained on the material stream.
struct MaterialInventoryCarry { PhysicalReal low[Nc]{}; EnergyReal energy=0; };

// Positive quantities leave the simulated system, including entrained pore gas.
// Kept separate from reacting gas and Lagrangian particle fluxes.
struct ShearRemoval {
    Real condensed[Nc]{},pore[Ns]{};
    Real energy=0,requested=0,limitedCells=0;
    CHMT_HD Real dryMass()const{
        Real m=0;for(int k=0;k<Nc;++k)m+=condensed[k];return m;
    }
    CHMT_HD Real poreMass()const{
        Real m=0;for(int k=0;k<Ns;++k)m+=pore[k];return m;
    }
};
}

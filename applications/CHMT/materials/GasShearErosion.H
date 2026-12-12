#pragma once
#include "core/MeshMotionPolicy.H"
#include <cmath>

namespace chmt {
// Use the accepted viscous traction, excluding pressure and mass advection.
CHMT_HD inline PhysicalReal acceptedShear(PhysicalVec3 traction,PhysicalVec3 sf,
    PhysicalReal area,PhysicalReal scale){
    if(!(area>0)||!finite(area)||!finite(scale)||scale<0)return -1;
    return mag(cross(traction,sf))*scale/area;
}
template<class T> CHMT_HD inline T shearPower(T excess,T exponent){
    return exponent==1?excess:exponent==2?excess*excess:std::pow(excess,exponent);
}
CHMT_HD inline Real shearExposureTime(Real tau,const ShearDetachmentLaw& law,Real dt){
    if(law.timeScale<=0||tau<=law.criticalStress)return 0;
    return dt*shearPower((tau-law.criticalStress)/law.criticalStress,law.exponent);
}
// The normal load is unchanged. Shielded tangential momentum belongs to the
// overlying material even with stripping off. The gas still sees the full flux.
CHMT_HD inline PhysicalVec3 substrateImpulse(PhysicalVec3 full,PhysicalVec3 traction,
    PhysicalVec3 sf,PhysicalReal area,PhysicalReal bare,Real dt,PhysicalReal scale){
    if(bare>=1)return full;
    const auto n=sf/area;
    const auto tangent=traction-n*dot(traction,n);
    return full-tangent*PhysicalReal(Real(1-bare)*area*dt*scale);
}
CHMT_HD inline Real shearMassOnBareArea(const GasShearLaw& law,PhysicalReal shear,
    PhysicalReal area,PhysicalReal temperature,EnergyReal low,Real ledgerDt,PhysicalReal bare,
    PhysicalReal strengthRatio=1){
    if(!finite(shear)||shear<0)return -1;
    if(bare<=0)return 0;
    PhysicalReal critical=law.criticalStress*strengthRatio;
    if(law.strengthLoss>0){
        const auto theta=((temperature-law.onset)+PhysicalReal(low))*law.inverseSpan;
        critical*=PhysicalReal(1)-law.strengthLoss*minValue(PhysicalReal(1),maxValue(PhysicalReal(0),theta));
    }
    if(!finite(critical)||!(critical>0))return -1;
    if(shear<=critical)return 0;
    const auto factor=shearPower((shear-critical)/critical,law.exponent);
    return Real(law.rate)*Real(factor)*Real(area)*ledgerDt*bare;
}

// Low part of the accepted FP32 inventory. Retained on the material stream.
struct MaterialInventoryCarry { PhysicalReal low[Nc]{}; EnergyReal energy=0; };

// Positive quantities leave the simulated system, including entrained pore gas.
// Kept separate from reacting gas and Lagrangian particle fluxes.
struct MechanicalRemoval {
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

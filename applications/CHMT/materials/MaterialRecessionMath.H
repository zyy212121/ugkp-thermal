#pragma once
#include "materials/Reaction.H"
namespace chmt {
enum class MaterialRecessionError : int {None,DonorEos,Constituent};


CHMT_HD inline Real recessionVolumeScale(const PhysicsConfig& p,const MaterialPrimitive& material,const SolidQ& q,Real volume){
    if(!hasThermalExpansion(p.meshMotion.policy))return 1;
    if(p.meshMotion.elastic||p.constitutive.enabled()){
        // Actual bulk stretch of the donor, including the effect of its supports.
        Real occupied=0;
        for(int k=0;k<Nc;++k)if(q.condensed[k]>0)
            occupied+=Real(q.condensed[k])/Real(p.condensed[k].rho);
        return occupied>0 ? volume*(1-Real(material.porosity))/occupied : 1;
    }
    const Real temperature=Real(material.temperature)+Real(material.temperatureLow);
    return ::exp(p.meshMotion.volumetricExpansionCoefficient*(temperature-p.meshMotion.referenceTemperature));
}

template<class Mass>
CHMT_HD inline MaterialRecessionError addMaterialRecessionTarget(
    const Mass* condensed,const SolidQ& donor,Real volume,const PhysicsConfig& physics,Real& target,Real* removedReferenceVolume=nullptr){
    if(physics.constitutive.enabled()){
        // At actual donor stretch the two porosity factors cancel. Surface
        // removal needs no caloric inversion or thermal property evaluation.
        Real occupied=0,removed=0;
        for(int k=0;k<Nc;++k){
            if(donor.condensed[k]==0&&condensed[k]==0)continue;
            const Real rho=physics.condensed[k].rho;
            if(!(rho>0)||!finite(rho)||!finite(condensed[k]))return MaterialRecessionError::Constituent;
            occupied+=Real(donor.condensed[k])/rho;
            removed+=Real(condensed[k])/rho;
        }
        if(!(volume>0&&occupied>0)||!finite(occupied)||!finite(volume))return MaterialRecessionError::DonorEos;
        if(removedReferenceVolume){
            const Real fraction=1-Real(donor.porosity);
            if(!(fraction>0))return MaterialRecessionError::DonorEos;
            *removedReferenceVolume+=removed/fraction;
        }
        target-=volume*(removed/occupied);
        return finite(target)?MaterialRecessionError::None:MaterialRecessionError::DonorEos;
    }
    MaterialPrimitive material;
    if(!recoverMaterial(donor,volume,physics,material))return MaterialRecessionError::DonorEos;
    const Real scale=recessionVolumeScale(physics,material,donor,volume);
    if(!finite(scale)||!(scale>0))return MaterialRecessionError::DonorEos;
    for(int c=0;c<Nc;++c)if(condensed[c]!=0){
        if(!finite(condensed[c])||!finite(physics.condensed[c].rho)||!(physics.condensed[c].rho>0))
            return MaterialRecessionError::Constituent;
        const Real reference=Real(condensed[c])/Real(physics.condensed[c].rho)/(Real(1)-Real(material.porosity));
        if(removedReferenceVolume)*removedReferenceVolume+=reference;
        target-=reference*scale;
    }
    return MaterialRecessionError::None;
}
CHMT_HD inline SurfaceFront materialRecessionFront(const SurfaceFront& previous,Real target,Real area,Real dt){
    SurfaceFront next=previous;
    next.solidNormalVelocity=PhysicalReal(area>0?target/(area*dt):0);
    next.normalVelocity=next.solidNormalVelocity;
    next.solidFront=previous.solidFront+dt*Real(next.solidNormalVelocity);
    next.gasFront=previous.gasFront+dt*Real(next.normalVelocity);
    return next;
}
}

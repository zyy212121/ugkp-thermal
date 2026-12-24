#pragma once
#include "materials/MaterialTransportMath.H"
#include "materials/MaterialCoolingLimit.H"
#include "materials/ConstitutiveReaction.H"
#include "materials/CondensedPacking.H"
#include <limits>

namespace chmt::implicitMaterial {
using constitutive::Amount;
using constitutive::components;
using constitutive::limited;
using constitutive::inventory;
using constitutive::residualRatio;
using constitutive::applyExtent;
using constitutive::updateReactions;
struct Face {
    int left,right,geometry;
    Amount transfer{};
    PhysicalReal sweptPore[Ns]{},darcyPore[Ns]{};
    bool sweptFromLeft=true,darcyFromLeft=true;
    EnergyReal sweptTemperatureOffset=0,darcyTemperatureOffset=0,energy=0;
};
struct PoreResponse {
    PhysicalReal velocityDiagonal=0;
    PhysicalReal pressure[Ns]{},fraction[Ns]{};
};
struct FaceEnergy {
    EnergyReal value=0,leftSlope=0,rightSlope=0;
};
CHMT_HD inline bool poreCorrections(const PhysicsConfig& p,PhysicalReal permeability,
    const MaterialPrimitive& left,const MaterialPrimitive& right,PhysicalReal leftVolume,PhysicalReal rightVolume,PhysicalReal diffusionLoss,
    const Amount& donor,const Amount& defect,PhysicalReal dt,PhysicalReal aleSensitivity,PhysicalReal spacing,PhysicalReal area,
    bool leftDonor,Amount& correction,PoreResponse& response) {
    const PhysicalReal donorVolume=leftDonor?leftVolume:rightVolume;
    const PhysicalReal donorDensity=leftDonor?left.poreDensity:right.poreDensity;
    const Real conductance=permeability>0&&spacing>0
        ?Real(permeability)*area/(Real(p.poreViscosity)*spacing):0;
    const Real integratedConductance=Real(dt)*conductance;
    const PhysicalReal orthogonalAdvection=donorVolume>0
        ?PhysicalReal(integratedConductance*absValue(PhysicalReal(left.pressure)-right.pressure)/donorVolume):0;
    response.velocityDiagonal=orthogonalAdvection;
    const PhysicalReal baseDiagonal=PhysicalReal(1)+aleSensitivity+orthogonalAdvection;
    const PhysicalReal compositionDiagonal=baseDiagonal+dt*diffusionLoss;
    PhysicalReal pressureResponse=0;
    if(integratedConductance!=0&&donorDensity!=0){
        const Real weight=integratedConductance*donorDensity;
        pressureResponse=PhysicalReal((leftVolume>0?weight*left.temperature/leftVolume:0)
            +(rightVolume>0?weight*right.temperature/rightVolume:0));
    }
    if(!(baseDiagonal>0)||!(compositionDiagonal>0)||!finite(compositionDiagonal)
        ||!finite(pressureResponse)||pressureResponse<0)return false;

    PhysicalReal donorMass=0,netDefect=0;
    for(int s=0;s<Ns;++s){
        donorMass+=maxValue(PhysicalReal(0),donor[Nc+s]);
        netDefect+=defect[Nc+s];
    }
    PhysicalReal netDiagonal=baseDiagonal;
    for(int s=0;s<Ns;++s){
        response.fraction[s]=donorMass>0?maxValue(PhysicalReal(0),donor[Nc+s])/donorMass:PhysicalReal(1)/Ns;
        correction[Nc+s]=(defect[Nc+s]-response.fraction[s]*netDefect)/compositionDiagonal;
    }
    for(int s=0;s<Ns;++s){
        const PhysicalReal sensitivity=pressureResponse*p.species[s].R;
        response.pressure[s]=sensitivity;
        netDiagonal+=sensitivity*response.fraction[s];
        netDefect-=sensitivity*correction[Nc+s];
    }
    if(!(netDiagonal>0)||!finite(netDiagonal)||!finite(netDefect))return false;
    const PhysicalReal netCorrection=netDefect/netDiagonal;
    for(int s=0;s<Ns;++s)correction[Nc+s]+=response.fraction[s]*netCorrection;
    return true;
}

template<bool Linearize>
CHMT_HD inline FaceEnergy faceEnergy(const Face& face,const PhysicsConfig& p,const PhysicalReal* temperature){
    const EnergyReal left=EnergyReal(temperature[face.left]);
    const EnergyReal right=face.right>=0?EnergyReal(temperature[face.right]):left;
    const EnergyReal sweptT=(face.sweptFromLeft?left:right)+face.sweptTemperatureOffset;
    const EnergyReal meanT=EnergyReal(.5)*left+EnergyReal(.5)*right;
    FaceEnergy result;
    auto& sweptSlope=face.sweptFromLeft?result.leftSlope:result.rightSlope;
    for(int c=0;c<Nc;++c){
        const EnergyReal mass=EnergyReal(face.transfer[c]);
        if(mass==0)continue;
        const auto& phase=p.condensed[c];
        result.value+=mass*condensedE(phase,sweptT);
        if constexpr(Linearize)sweptSlope+=mass*(EnergyReal(phase.cp0)+EnergyReal(phase.cp1)*sweptT);
    }
    for(int s=0;s<Ns;++s){
        const auto& species=p.species[s];
        const EnergyReal swept=EnergyReal(face.sweptPore[s]);
        const EnergyReal darcy=EnergyReal(face.darcyPore[s]);
        const EnergyReal diffusive=EnergyReal(face.transfer[Nc+s])-swept-darcy;
        if(swept!=0){
            result.value+=swept*speciesE(species,sweptT);
            if constexpr(Linearize)sweptSlope+=swept*speciesCv(species,sweptT);
        }
        if(darcy!=0){
            const bool fromLeft=darcy>0;
            const EnergyReal T=(fromLeft?left:right)
                +(fromLeft==face.darcyFromLeft?face.darcyTemperatureOffset:EnergyReal(0));
            result.value+=darcy*speciesH(species,T);
            if constexpr(Linearize)(fromLeft?result.leftSlope:result.rightSlope)+=darcy*speciesCp(species,T);
        }
        if(diffusive!=0){
            result.value+=diffusive*speciesH(species,meanT);
            if constexpr(Linearize){
                const EnergyReal slope=EnergyReal(.5)*diffusive*speciesCp(species,meanT);
                result.leftSlope+=slope;result.rightSlope+=slope;
            }
        }
    }
    return result;
}

CHMT_HD inline void applyFaceEnergy(const Face& face,EnergyReal flux,EnergyReal* target){
    target[face.left]-=flux;
    if(face.right>=0)target[face.right]+=flux;
}

struct CellThermal {EnergyReal anchor,minimum,capacity;};

template<bool FluxPredictor=false>
CHMT_HD inline const char* prepareCell(Amount mass,const Amount& initial,PhysicalReal temperature,
    Real volume,Real baseVolume,const PhysicsConfig& p,const SolidQ& base,SolidQ& q,MaterialCaloric& caloric,MaterialPrimitive& primitive,
    int cell,const MaterialInventoryCarry* before=nullptr,const MaterialInventoryCarry* after=nullptr,DenseSweep sweep={}){
    for(int k=0;k<components;++k){
        if(!finite(mass[k])||mass[k]<-maxValue(p.tolerances.absoluteMass,
            PhysicalReal(32)*std::numeric_limits<PhysicalReal>::epsilon()*absValue(initial[k]))){
            return "invalid implicit inventory";
        }
        if(mass[k]<0)mass[k]=0;
    }
    q=inventory(mass);
    if(hasThermalExpansion(p.meshMotion.policy)){
        q.porosity=base.porosity;
        bool dry=!p.enableReactions&&base.porosity==0;
        for(int k=0;k<Ns&&dry;++k)dry=base.pore[k]==0&&q.pore[k]==0;
        // A dense, dry predictor has no pore pressure or pore heat inventory.
        // Its face sweep has not been applied yet, so the old mass and new
        // volume do not describe a packing state. The post-transfer call
        // always recomputes the packing with the signed face ledger.
        if((hasSurfaceRecession(p.meshMotion.policy)||p.enableReactions)&&!(FluxPredictor&&dry)){
            // The material solve sees the recession-only mesh. Change its packing
            // with inventory and cell volume; subsequent dilation transports this porosity.
            Real occupied=0,change=0;
            for(int k=0;k<Nc;++k){
                if(base.condensed[k]==0 && q.condensed[k]==0)continue;
                const Real density=p.condensed[k].rho;
                if(!(density>0))return "invalid condensed reference density";
                const Real initialLow=before?Real(before->low[k]):0;
                const Real deltaLow=after?Real(after->low[k])-initialLow:0;
                occupied+=(Real(base.condensed[k])+initialLow)/density;
                change+=((Real(q.condensed[k])-Real(base.condensed[k]))+deltaLow)/density;
            }
            if(!(occupied>0 && baseVolume>0 && volume>0))return "invalid initial condensed or mesh volume";
            q.porosity=PhysicalReal(transportedPorosity(base.porosity,occupied,change,
                baseVolume,volume,dry,p.numerics.meshMotion.relativeVolumeTolerance,sweep));
        }
    }
    bool numerical=true;
    if(makeMaterialCaloric(q,p,caloric,numerical)!=MaterialCaloricCode::Success)
        return "invalid implicit material caloric inventory";
    if(!finite(temperature)||temperature<=0){
        return "invalid coupled material temperature";
    }
    q.energy=EnergyReal(caloric.energy(PhysicalReal(temperature)));
    if(!recoverMaterial(q,volume,p,primitive,nullptr,cell)){
        return "inadmissible implicit material constitutive state";
    }
    q.porosity=primitive.porosity;
    return nullptr;
}

CHMT_HD inline const char* updateMass(Face& f,Amount& left,Amount* right,const Real* volumes,
    const PhysicsConfig& p,const MaterialPrimitive* primitive,const SolidQ& flux,const MaterialFaceTransport& split,
    PhysicalReal diffusionLoss,PhysicalReal spacing,PhysicalReal area,Real ale,PhysicalReal dt,
    bool darcy,bool diffusion,PhysicalReal& residual,DenseSweep& leftSweep,DenseSweep* rightSweep){
    f.sweptFromLeft=ale<=0||!right;
    const int sweptDonor=f.sweptFromLeft?f.left:f.right;
    const PhysicalReal aleSensitivity=absValue(PhysicalReal(ale))/PhysicalReal(volumes[sweptDonor]);
    f.sweptTemperatureOffset=ale!=0?split.sweptTemperature-EnergyReal(primitive[sweptDonor].temperature):EnergyReal(0);
    f.darcyFromLeft=split.darcyFromLeft;
    if(right){
        const int darcyDonor=f.darcyFromLeft?f.left:f.right;
        f.darcyTemperatureOffset=split.darcyTemperature-EnergyReal(primitive[darcyDonor].temperature);
    }
    Amount defect{},correction{};
    for(int k=0;k<components;++k){
        const PhysicalReal flow=k<Nc?flux.condensed[k]:k<Nc+Ns?flux.pore[k-Nc]:flux.progress[k-Nc-Ns];
        const PhysicalReal desired=dt*flow;
        defect[k]=desired-f.transfer[k];
        correction[k]=defect[k]/(PhysicalReal(1)+aleSensitivity);
        if(!finite(desired)||!finite(defect[k])){
            return "nonfinite implicit material mass flux";
        }
        residual=maxValue(residual,residualRatio(defect[k],desired,f.transfer[k],
            right?maxValue(left[k],(*right)[k]):left[k],p.tolerances));
    }
    PoreResponse response;
    if(right&&(darcy||diffusion)){
        const auto& a=primitive[f.left];const auto& b=primitive[f.right];
        const bool leftDonor=darcy?f.darcyFromLeft:f.sweptFromLeft;
        if(!poreCorrections(p,split.permeability,a,b,a.porosity*PhysicalReal(volumes[f.left]),b.porosity*PhysicalReal(volumes[f.right]),
            diffusionLoss,leftDonor?left:*right,defect,dt,aleSensitivity,spacing,area,leftDonor,correction,response))
            return "nonfinite implicit pore mass preconditioner";
    }
    PhysicalReal fraction=1;
    for(int k=0;k<components;++k){
        const PhysicalReal delta=correction[k];
        if(!finite(delta)){return "nonfinite implicit mass correction";}
        const PhysicalReal leftAvailable=maxValue(PhysicalReal(0),left[k]);
        if(delta>leftAvailable)fraction=minValue(fraction,leftAvailable/delta);
        if(right){
            const PhysicalReal rightAvailable=maxValue(PhysicalReal(0),(*right)[k]);
            if(-delta>rightAvailable)fraction=minValue(fraction,rightAvailable/(-delta));
        }
    }
    PhysicalReal pressureCorrection=0;
    for(int s=0;s<Ns;++s)pressureCorrection+=response.pressure[s]*correction[Nc+s];
    for(int s=0;s<Ns;++s){
        const PhysicalReal sweptGoal=dt*split.sweptPore[s],darcyGoal=dt*split.darcyPore[s];
        const auto inventory=right?maxValue(left[Nc+s],(*right)[Nc+s]):left[Nc+s];
        const PhysicalReal priorDiffusion=f.transfer[Nc+s]-f.sweptPore[s]-f.darcyPore[s];
        const PhysicalReal diffusiveGoal=dt*split.diffusivePore[s];
        residual=maxValue(residual,residualRatio(sweptGoal-f.sweptPore[s],sweptGoal,f.sweptPore[s],inventory,p.tolerances));
        residual=maxValue(residual,residualRatio(darcyGoal-f.darcyPore[s],darcyGoal,f.darcyPore[s],inventory,p.tolerances));
        residual=maxValue(residual,residualRatio(diffusiveGoal-priorDiffusion,diffusiveGoal,priorDiffusion,inventory,p.tolerances));
        f.sweptPore[s]+=fraction*(sweptGoal-f.sweptPore[s]-aleSensitivity*correction[Nc+s]);
        f.darcyPore[s]+=fraction*(darcyGoal-f.darcyPore[s]
            -response.velocityDiagonal*correction[Nc+s]-response.fraction[s]*pressureCorrection);
    }
    for(int k=0;k<components;++k){
        const PhysicalReal minDelta=right?-maxValue(PhysicalReal(0),(*right)[k]):-std::numeric_limits<PhysicalReal>::max();
        const PhysicalReal delta=limited(fraction*correction[k],minDelta,maxValue(PhysicalReal(0),left[k]));
        left[k]-=delta;
        if(right)(*right)[k]+=delta;
        f.transfer[k]+=delta;
    }
    if(ale!=0&&!p.enableReactions&&hasThermalExpansion(p.meshMotion.policy)
        &&hasSurfaceRecession(p.meshMotion.policy)&&primitive[sweptDonor].porosity==0){
        // Condensed matter crosses this face only by mesh motion. The
        // unmodified flux is its donor density times the signed sweep.
        Real target=0,actual=0;
        for(int k=0;k<Nc;++k){
            const PhysicalReal desired=dt*flux.condensed[k];
            if(desired==0&&f.transfer[k]==0)continue;
            const Real rho=p.condensed[k].rho;
            if(!(rho>0))return "invalid swept material reference density";
            target+=Real(desired)/rho;
            actual+=Real(f.transfer[k])/rho;
        }
        leftSweep.add(-actual,-target,ale);
        if(rightSweep)rightSweep->add(actual,target,-ale);
    }
    for(int s=0;s<Ns;++s){
        if(!right||(!darcy&&!diffusion))f.sweptPore[s]=f.transfer[Nc+s];
        if(!right||!darcy)f.darcyPore[s]=0;
        else if(!diffusion)f.darcyPore[s]=f.transfer[Nc+s]-f.sweptPore[s];
    }
    return nullptr;
}

CHMT_HD inline bool setThermalBounds(const MaterialCaloric& law,PhysicalReal temperature,CellThermal& cell,
    bool coolingLimit){
    if(!finite(cell.anchor)||!(cell.capacity>0)||!finite(cell.capacity))return false;
    cell.minimum=cell.anchor;
    if(coolingLimit){
        const EnergyReal limit=lowestCoolingEnergy(law,EnergyReal(temperature),cell.capacity);
        if(!finite(limit))return false;
        const EnergyReal reserve=EnergyReal(4)*std::numeric_limits<EnergyReal>::epsilon()
            *maxValue(absValue(cell.anchor),absValue(limit));
        cell.minimum=minValue(cell.anchor,limit+reserve);
    }
    return true;
}

CHMT_HD inline bool prepareThermalCell(const MaterialCaloric& law,PhysicalReal temperature,CellThermal& cell,
    bool coolingLimit=true){
    cell.anchor=law.energy(temperature);
    cell.capacity=law.capacity(temperature);
    return setThermalBounds(law,temperature,cell,coolingLimit);
}

CHMT_HD inline const char* updateEnergy(Face& face,const PhysicsConfig& p,const PhysicalReal* temperature,
    const CellThermal* cells,const EnergyReal* conduction,EnergyReal* target){
    const auto flux=faceEnergy<true>(face,p,temperature);
    const auto& left=cells[face.left];
    const EnergyReal leftEnergy=target[face.left]+conduction[face.left];
    const EnergyReal leftResponse=flux.leftSlope/left.capacity;
    EnergyReal defect=flux.value-face.energy+leftResponse*(leftEnergy-left.anchor);
    EnergyReal diagonal=EnergyReal(1)+maxValue(EnergyReal(0),leftResponse);
    EnergyReal lower=-std::numeric_limits<EnergyReal>::max();
    if(face.right>=0){
        const auto& right=cells[face.right];
        const EnergyReal rightEnergy=target[face.right]+conduction[face.right];
        const EnergyReal rightResponse=flux.rightSlope/right.capacity;
        defect+=rightResponse*(rightEnergy-right.anchor);
        diagonal+=maxValue(EnergyReal(0),-rightResponse);
        lower=-maxValue(EnergyReal(0),rightEnergy-right.minimum);
    }
    if(!finite(defect)||!finite(diagonal)){
        return "nonfinite implicit material face energy";
    }
    const EnergyReal upper=maxValue(EnergyReal(0),leftEnergy-left.minimum);
    const EnergyReal prior=face.energy;
    face.energy+=limited(defect/diagonal,lower,upper);
    if(!finite(face.energy))return "nonfinite material face energy transfer";
    applyFaceEnergy(face,face.energy-prior,target);
    return nullptr;
}

CHMT_HD inline bool checkFaceEnergy(const Face& face,const PhysicsConfig& p,const PhysicalReal* temperature,
    const SolidQ* state,EnergyReal absolute,EnergyReal relative,EnergyReal& residual){
    const EnergyReal requested=faceEnergy<false>(face,p,temperature).value;
    const EnergyReal difference=requested-face.energy;
    if(!finite(difference))return false;
    const EnergyReal inventory=face.right>=0
        ?maxValue(absValue(state[face.left].energy),absValue(state[face.right].energy))
        :absValue(state[face.left].energy);
    const EnergyReal scale=maxValue(EnergyReal(1),maxValue(absValue(requested),absValue(face.energy)));
    const EnergyReal allowed=absolute+relative*scale+EnergyReal(8)*std::numeric_limits<EnergyReal>::epsilon()*inventory;
    residual=maxValue(residual,absValue(difference)/maxValue(allowed,std::numeric_limits<EnergyReal>::min()));
    return true;
}

}

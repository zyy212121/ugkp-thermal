#ifndef CHMT_ABLATION_INTERFACEMATH_H
#define CHMT_ABLATION_INTERFACEMATH_H
#include "materials/Reaction.H"
#include "coupling/ExchangeLedger.H"
#include "gpu/CommonGasTraction.H"
#include "../../../common/gasNumerics/CompressibleWallFunction.H"
#include "../../../common/gasWall/WallModel.H"
#include "ablation/SurfaceRootOffset.H"
namespace chmt {
CHMT_HD inline PhysicalVec3 physicalVectorInput(Vec3 value){
    return {PhysicalReal(value.x),PhysicalReal(value.y),PhysicalReal(value.z)};
}
CHMT_HD inline EnergyReal surfaceEnergyDot(PhysicalVec3 a,PhysicalVec3 b){return dot(a,b);}
CHMT_HD inline bool interfaceFailure(const PhysicsConfig& p,unsigned site,PhysicalReal value,int component=-1,
    ugkp::diagnostics::Code code=ugkp::diagnostics::Code::InvalidPhysicalState,PhysicalReal reference=0) {
    using namespace ugkp::diagnostics;
    if(p.diagnostics)recordFatal(p.diagnostics,makeRecord(finite(value)?code:Code::NonFinite,site,38,0,
        EntityKind::Face,-1,component,value,reference,0,Quantity::Accuracy));
    return false;
}



CHMT_HD inline bool surfacePressureFailure(const PhysicsConfig& p,PhysicalReal pressure) {
    return interfaceFailure(p,3844,pressure);
}
CHMT_HD inline bool surfaceEnergyFailure(const PhysicsConfig& p,PhysicalReal residual,PhysicalReal phaseEnergy) {
    return interfaceFailure(p,3847,residual,-1,ugkp::diagnostics::Code::NonFinite,phaseEnergy);
}
CHMT_HD inline bool surfaceGeometryFailure(const PhysicsConfig& p,PhysicalReal area,PhysicalReal distance) {
    return interfaceFailure(p,3826,area,-1,ugkp::diagnostics::Code::InvalidPhysicalState,distance);
}
CHMT_HD inline void surfaceNormalWarning(const PhysicsConfig& p,Real residual) {
    reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3827,residual,PhysicalReal(1e-12));
}
CHMT_HD inline void surfaceAreaWarning(const PhysicsConfig& p,PhysicalReal areaResidual,PhysicalReal normalResidual) {
    reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3828,areaResidual,normalResidual);
}

CHMT_HD inline PhysicalReal interfacePartialPressure(PhysicalReal pressure, const PhysicalReal* Y,
    const PhysicsConfig& p, int species) {
    PhysicalReal R=0;
    for (int s=0; s<Ns; ++s) R+=Y[s]*p.species[s].R;
    return R>0 ? pressure*Y[species]*p.species[species].R/R : undefinedValue();
}
#include "InterfaceCompositionArithmetic.H"


template<bool Report>
CHMT_HD inline bool compositionInputFailure(const PhysicsConfig& p,PhysicalReal value,int component=-1) {
    if(Report)return interfaceFailure(p,3840,value,component);
    return false;
}
template<bool Report>
CHMT_HD inline bool compositionArithmeticFailure(const PhysicsConfig& p,PhysicalReal value,int component=-1) {
    if(Report)return interfaceFailure(p,3841,value,component,ugkp::diagnostics::Code::NonFinite);
    return false;
}
CHMT_HD inline bool compositionConfigurationFailure(const PhysicsConfig& p,PhysicalReal value,int component=-1,
    ugkp::diagnostics::Code code=ugkp::diagnostics::Code::InvalidPhysicalState) {
    return interfaceFailure(p,3842,value,component,code);
}


struct CompositionResidualInputs {
    PhysicalReal gasR[Ns]{},totalFlux=0;
};
template<bool Report>
CHMT_HD inline bool prepareCompositionResidual(const PhysicalReal* bulk,const PhysicalReal* Js,
    const PhysicsConfig& p,CompositionResidualInputs& input) {
    for(int i=0;i<Ns;++i){
        input.gasR[i]=p.species[i].R;
        if(!finite(bulk[i]))return compositionInputFailure<Report>(p,bulk[i],i);
        if(!finite(Js[i]))return compositionInputFailure<Report>(p,Js[i],i);
        if(!finite(input.gasR[i])||input.gasR[i]<=0)return compositionInputFailure<Report>(p,input.gasR[i],i);
        if(!finite(p.gasDiffusivity[i])||p.gasDiffusivity[i]<0)
            return compositionInputFailure<Report>(p,p.gasDiffusivity[i],i);
    }
    if(!composition_detail::scaledSum(Js,nullptr,input.totalFlux))
        return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),-1);
    return true;
}
template<bool Report>
CHMT_HD inline bool compositionResidualPolicy(const PhysicalReal* Y,const PhysicalReal* bulk,const PhysicalReal* Js,
    PhysicalReal pressure,PhysicalReal T,PhysicalReal distance,const PhysicsConfig& p,PhysicalReal* residual,PhysicalReal* jacobian,
    const CompositionResidualInputs* prepared=nullptr) {
    using namespace composition_detail;
    PhysicalReal localGasR[Ns]{},R=0,J=prepared?prepared->totalFlux:0,S=0,a[Ns]{},difference[Ns]{};
    const PhysicalReal* gasR=prepared?prepared->gasR:localGasR;
    for(int i=0;i<Ns;++i){
        if(!finite(Y[i]))return compositionInputFailure<Report>(p,Y[i],i);
        if(!prepared){
            localGasR[i]=p.species[i].R;
            if(!finite(bulk[i]))return compositionInputFailure<Report>(p,bulk[i],i);
            if(!finite(Js[i]))return compositionInputFailure<Report>(p,Js[i],i);
            if(!finite(gasR[i])||gasR[i]<=0)return compositionInputFailure<Report>(p,gasR[i],i);
            if(!finite(p.gasDiffusivity[i])||p.gasDiffusivity[i]<0)
                return compositionInputFailure<Report>(p,p.gasDiffusivity[i],i);
        }
    }
    if(!scaledSum(gasR,Y,R)||(!prepared&&!scaledSum(Js,nullptr,J)))
        return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),-1);
    const PhysicalReal denominators[]={R,pressure,T,distance};
    for(int component=0;component<4;++component)
        if(!finite(denominators[component])||!(denominators[component]>0))
            return compositionInputFailure<Report>(p,denominators[component],component);
    DiffusionState diffusionState(pressure,T,distance,R);
    for(int i=0;i<Ns;++i){

        if(!diffusionState.scale(gasMolecularDiffusivity(p,i,T,pressure),a[i])
            ||!sumFinite(Y[i],-bulk[i],difference[i]))
            return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),i);
        PhysicalReal term=0;
        if(!productFinite(a[i],difference[i],term)||!sumFinite(S,term,S))
            return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),i);
    }
    for(int i=0;i<Ns;++i){
        PhysicalReal first=0,second=0,diffusion=0,advective=0,value=0;
        if(!productFinite(a[i],difference[i],first)||!productFinite(Y[i],S,second)
            ||!sumFinite(first,-second,diffusion)||!productFinite(J,Y[i],advective)
            ||!sumFinite(advective,diffusion,value)||!sumFinite(value,-Js[i],residual[i]))
            return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),i);
        if(jacobian)for(int j=0;j<Ns;++j){
            PhysicalReal diagonal=0,off=0,ratio=0,thermo=0;
            if(i==j && (!sumFinite(J,a[i],diagonal)||!sumFinite(diagonal,-S,diagonal)))
                return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),i);
            bool thermoFinite=productFinite(diffusion,gasR[j],thermo)&&quotientFinite(thermo,R,thermo);
            if(!thermoFinite)thermoFinite=quotientFinite(gasR[j],R,ratio)&&productFinite(diffusion,ratio,thermo);
            if(!productFinite(Y[i],a[j],off)||!thermoFinite||!sumFinite(diagonal,-off,value)
                ||!sumFinite(value,-thermo,jacobian[i*Ns+j]))
                return compositionArithmeticFailure<Report>(p,std::numeric_limits<PhysicalReal>::infinity(),i);
        }
    }
    return true;
}
CHMT_HD inline bool compositionResidual(const PhysicalReal* Y,const PhysicalReal* bulk,const PhysicalReal* Js,
    PhysicalReal pressure,PhysicalReal T,PhysicalReal distance,const PhysicsConfig& p,PhysicalReal* residual,PhysicalReal* jacobian) {
    return compositionResidualPolicy<true>(Y,bulk,Js,pressure,T,distance,p,residual,jacobian);
}
#include "InterfaceComposition.H"
CHMT_HD inline bool interfaceComposition(const PhysicalReal* Js,const PhysicalReal* suppliedBulk,
    PhysicalReal pressure,PhysicalReal T,PhysicalReal distance,const PhysicsConfig& p,
    PhysicalReal absoluteFluxTolerance,PhysicalReal* out) {
 PhysicalReal bulk[Ns]{},J=0,scale=0,sum=0,maxD=0;
 CompositionResidualInputs inputs;
 const PhysicalReal denominators[]={pressure,T,distance};
 for(int c=0;c<3;++c)if(!finite(denominators[c])||!(denominators[c]>0))
  return compositionInputFailure<true>(p,denominators[c],c+1);
 for(int i=0;i<Ns;++i){
  inputs.gasR[i]=p.species[i].R;
  bulk[i]=suppliedBulk[i];if(!clipPhysicsMassFraction(p,bulk[i],3805,i))return false;
  if(!finite(Js[i]))return compositionConfigurationFailure(p,Js[i],i);
  if(!finite(p.gasDiffusivity[i])||p.gasDiffusivity[i]<0)
   return compositionConfigurationFailure(p,p.gasDiffusivity[i],i);
  if(!finite(p.species[i].R)||!(p.species[i].R>0))return compositionConfigurationFailure(p,p.species[i].R,i);
  scale=maxValue(scale,absValue(Js[i]));sum+=bulk[i];maxD=maxValue(maxD,gasMolecularDiffusivity(p,i,T,pressure));
 }
 if(!composition_detail::scaledSum(Js,nullptr,J))
  return compositionConfigurationFailure(p,J,-1,ugkp::diagnostics::Code::NonFinite);
 if(!finite(absoluteFluxTolerance)||absoluteFluxTolerance<0)
  return compositionConfigurationFailure(p,absoluteFluxTolerance);
 if(!finite(p.tolerances.relativeMass)||p.tolerances.relativeMass<0)
  return compositionConfigurationFailure(p,p.tolerances.relativeMass);
 if(!(sum>0))return compositionConfigurationFailure(p,sum);
 if(!closeEnough(sum,1,PhysicalReal(1e-13),p.tolerances.relativeMass))
  reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3806,sum-1,0);
 PhysicalReal relativeScale=0;for(int i=0;i<Ns;++i)if(scale>0)relativeScale+=absValue(Js[i]/scale);
 PhysicalReal tolerance=0,relative=0;
 if(!composition_detail::productFinite(p.tolerances.relativeMass,relativeScale,relative)
     ||!composition_detail::productFinite(relative,scale,relative)
     ||!composition_detail::sumFinite(absoluteFluxTolerance,relative,tolerance))tolerance=std::numeric_limits<PhysicalReal>::infinity();
 inputs.totalFlux=J;
 if(maxD==0)return composition_detail::linearComposition(Js,bulk,J,pressure,T,distance,p,tolerance,out,nullptr,&inputs);
 return composition_detail::scalarSolve(Js,bulk,pressure,T,distance,p,tolerance,out,nullptr,&inputs);
}


CHMT_HD inline bool interfaceSpeciesModelFailure(const PhysicsConfig& p,PhysicalReal value,
    int component,PhysicalReal reference=0) {
    return interfaceFailure(p,3843,value,component,
        ugkp::diagnostics::Code::MissingOperator,reference);
}
template<class FractionReal>
CHMT_HD inline bool makeInterfacePrimitive(const FractionReal* suppliedY, EnergyReal T, EnergyReal pressure,
    PhysicalVec3 tangentialVelocity, PhysicalVec3 normal, EnergyReal normalSpeed, EnergyReal J,
    const PhysicsConfig& p, GasPrimitive& out,bool* numericalFailure=nullptr) {
    (void)numericalFailure;
    PhysicalReal Y[Ns]{};
    for(int species=0;species<Ns;++species){Y[species]=suppliedY[species];
        if(!clipPhysicsMassFraction(p,Y[species],3809,species))return false;}
    EnergyReal R=0, cv=0, sum=0;
    const GasThermoAdapter<Ns> thermo(p.species);
    const auto thermoView=thermo.view(p.diagnostics);
    for (int s=0; s<Ns; ++s) {
        if(!finite(p.species[s].R)||!(p.species[s].R>0)||!validSpecies(p.species[s]))return interfaceSpeciesModelFailure(p,
            (!finite(p.species[s].R)||p.species[s].R<=0)?p.species[s].R:static_cast<PhysicalReal>(p.species[s].model),s,p.species[s].R);
        if(!finite(Y[s])||Y[s]<0)return interfaceFailure(p,3856,Y[s],s);
        if(!finite(T)||T<=0)return interfaceFailure(p,3857,T,-1);
        R+=EnergyReal(Y[s])*EnergyReal(p.species[s].R);
        cv+=EnergyReal(Y[s])*ugkwp::speciesCv(s,T,thermoView);
        sum+=EnergyReal(Y[s]);
    }
    if(!finite(cv)||cv<=0){using namespace ugkp::diagnostics;
        if(p.diagnostics)recordFatal(p.diagnostics,makeRecord(finite(cv)?Code::InvalidPhysicalState:Code::NonFinite,
            3861,38,0,EntityKind::Face,-1,-1,cv,T,0,Quantity::HeatCapacity));return false;}
    if(!finite(sum)||!finite(pressure)||!finite(R)||pressure<=0||R<=0)return false;
    if(!closeEnough(sum,1,PhysicalReal(1e-13),p.tolerances.relativeMass))
        reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3817,sum-1,0);
    GasPrimitive state;
    state.temperature=T; state.pressure=pressure; state.rho=pressure/(R*T);
    const EnergyReal tangentNormal=surfaceEnergyDot(tangentialVelocity,normal);
    const EnergyReal velocityCorrection=normalSpeed+J/EnergyReal(state.rho)-tangentNormal;
    state.velocity={EnergyReal(tangentialVelocity.x)+EnergyReal(normal.x)*velocityCorrection,
        EnergyReal(tangentialVelocity.y)+EnergyReal(normal.y)*velocityCorrection,
        EnergyReal(tangentialVelocity.z)+EnergyReal(normal.z)*velocityCorrection};
    state.soundSpeed=std::sqrt((EnergyReal(1)+R/cv)*R*T);
    for (int s=0; s<Ns; ++s) state.Y[s]=Y[s];
    if ((!finite(state.velocity) || !finite(state.rho) || state.rho<=0)) return false;
    out=state; return true;
}


struct GasWallClosureContext {
    int treatment=-1;
    CHMT_HD ugkwp::gaswall::WallFamily family(const PhysicsConfig& p)const{
        return treatment<0?p.wallModel.family:ugkwp::gaswall::WallFamily(treatment);
    }
    ugkwp::GasMechanismView<EnergyReal,Ns> mechanism{};
    ugkwp::gaswall::WallMatchingState<EnergyReal,Ns> matching{};
    ugkwp::gaswall::WallOwnerQuadrature<EnergyReal> quadrature{};


    EnergyReal matchingPressure=0,mechanicalPressure=0,matchingDistance=0,ownerDistance=0;
    void* workspace=nullptr;int workspaceCapacity=48;
    ugkwp::gaswall::WallStatus* failureStatus=nullptr;

    ugkwp::gaswall::WallOutput<EnergyReal,Ns>* teamOutput=nullptr;
    ugkp::diagnostics::DeviceContext* teamDiagnostics=nullptr;
    const PhysicsConfig* quietPhysics=nullptr;
};
CHMT_HD inline EnergyReal surfaceRelativeEnergyTolerance(const PhysicsConfig& p) {
    const EnergyReal value=EnergyReal(p.tolerances.relativeEnergy);
    return finite(value)&&value>=0?maxValue(value,EnergyReal(32)*std::numeric_limits<EnergyReal>::epsilon()):value;
}
struct InterfaceGasClosure {
    GasPrimitive trace{};PhysicalVec3 traction{};EnergyReal conductiveHeatFlux=0;
    ugkwp::gaswall::WallExchangeOutput<EnergyReal,Ns> layer{};
};
template<class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool evaluateInterfaceGasClosure(const GasPrimitive& bulk,const GasGradient& inputGradient,
    EnergyReal temperature,EnergyReal distance,PhysicalVec3 velocity,PhysicalVec3 normal,EnergyReal normalSpeed,
    const PhysicalReal* species,PhysicalReal fluxTolerance,const PhysicsConfig& p,
    const GasWallClosureContext& context,InterfaceGasClosure& output,bool* numericalFailure=nullptr,
    const Team& team=Team{},EnergyReal temperatureLow=0,const PhysicalReal* suctionReference=nullptr,
    bool thermalTrial=false,EnergyReal suctionDiffusiveLoss=0) {
    InterfaceGasClosure result;
    const auto family=context.family(p);
    if(family==ugkwp::gaswall::WallFamily::BoundaryLayer){
        if((p.material.gasContactResistance!=0))return false;
        const GasThermoAdapter<Ns> thermo(p.species);
        ugkwp::gaswall::WallInput<EnergyReal,Ns> input;
        input.pressure=context.matchingPressure;input.temperature=temperature;
        input.prescribedTemperatureLow=temperatureLow;
        input.matchingDistance=context.matchingDistance;input.ownerDistance=context.ownerDistance;
        input.matching=context.matching;input.quadrature=context.quadrature;
        input.model.thermo=thermo.view();
        input.diagnostics=p.diagnostics;
        if(context.teamOutput)input.diagnostics=team.broadcast(p.diagnostics!=nullptr)?context.teamDiagnostics:nullptr;
        input.model.thermo.diagnostics=input.diagnostics;
        EnergyReal elements[Ns*Ne]{};input.model.thermo.elementCount=p.nElements;input.model.thermo.elementComposition=elements;
        for(int s=0;s<Ns;++s)for(int e=0;e<p.nElements;++e)elements[s*p.nElements+e]=EnergyReal(p.species[s].element[e])*thermo.data[s].molarMass;
        input.model.mechanism=context.mechanism;input.model.mode=p.gasMode;
        input.model.molecularViscosity=molecularTransportView(p);input.model.viscosity=p.gasViscosity;input.model.conductivity=p.gasConductivity;input.model.molecularPrandtl=p.gasTransportCoefficients.prandtlSpecies>=0?PhysicalReal(1):PhysicalReal(0);
        ugkwp::configureSstModel(input.model.sstCoefficients,p.sst);
        const EnergyReal correction=normalSpeed-surfaceEnergyDot(velocity,normal);
        velocity={EnergyReal(velocity.x)+EnergyReal(normal.x)*correction,
            EnergyReal(velocity.y)+EnergyReal(normal.y)*correction,EnergyReal(velocity.z)+EnergyReal(normal.z)*correction};
        input.velocity[0]=velocity.x;input.velocity[1]=velocity.y;input.velocity[2]=velocity.z;
        input.normal[0]=normal.x;input.normal[1]=normal.y;input.normal[2]=normal.z;
        for(int s=0;s<Ns;++s){input.massFlux[s]=species[s];input.model.diffusivity[s]=p.gasDiffusivity[s];}
        input.suctionReference=suctionReference;
        input.suctionDiffusiveLoss=suctionDiffusiveLoss;
        auto config=p.wallModel;config.enableSst=p.enableSst;
        if(thermalTrial)input.heatBalanceTarget=EnergyReal(.5)*surfaceRelativeEnergyTolerance(p);
        config.turbulentPrandtl=p.sst.turbulentPrandtl;config.turbulentSchmidt=p.sst.turbulentSchmidt;
        ugkwp::gaswall::WallStatus status;
        ugkwp::gaswall::WallOutput<EnergyReal,Ns> localLayer;
        auto& solvedLayer=context.teamOutput?*context.teamOutput:localLayer;
        bool accepted=false;
        if(config.model==ugkwp::gaswall::BoundaryLayerModel::ConstantTransport)
        {
            if(team.leader())accepted=ugkwp::gaswall::evaluateConstantTransportWall(input,config,solvedLayer,status);
            accepted=team.broadcast(accepted);
        }
        else if(context.workspace){
            if(context.workspaceCapacity==24)accepted=ugkwp::gaswall::evaluateWallModelWithTeam(input,config,*static_cast<ugkwp::gaswall::WallWorkspace<EnergyReal,Ns,24>*>(context.workspace),solvedLayer,status,team);
            else if(context.workspaceCapacity==48)accepted=ugkwp::gaswall::evaluateWallModelWithTeam(input,config,*static_cast<ugkwp::gaswall::WallWorkspace<EnergyReal,Ns,48>*>(context.workspace),solvedLayer,status,team);
            else if(context.workspaceCapacity==128)accepted=ugkwp::gaswall::evaluateWallModelWithTeam(input,config,*static_cast<ugkwp::gaswall::WallWorkspace<EnergyReal,Ns,128>*>(context.workspace),solvedLayer,status,team);
        }
        if(!accepted){if(numericalFailure)*numericalFailure=false;if(team.leader()&&context.failureStatus)*context.failureStatus=status;return false;}
        result.layer=solvedLayer;
        PhysicalReal mass=0;for(int s=0;s<Ns;++s)mass+=species[s];
        if(!makeInterfacePrimitive(result.layer.traceMassFraction,temperature,input.pressure,velocity,normal,
            normalSpeed,mass,p,result.trace,numericalFailure))return false;
        result.traction={result.layer.traction[0],result.layer.traction[1],result.layer.traction[2]};
        result.conductiveHeatFlux=result.layer.conductiveHeatFlux;
    }else{


        if(family!=ugkwp::gaswall::WallFamily::LowRe&&family!=ugkwp::gaswall::WallFamily::WallFunction)return false;
        PhysicalReal Y[Ns]{},mass=0;for(int s=0;s<Ns;++s)mass+=species[s];
        if(!interfaceComposition(species,bulk.Y,bulk.pressure,temperature,distance,p,fluxTolerance,Y)
            ||!makeInterfacePrimitive(Y,temperature,bulk.pressure,velocity,normal,normalSpeed,mass,p,result.trace,numericalFailure))return false;
        GasGradient gradient=surfaceVelocityGradient(inputGradient,bulk.velocity,result.trace.velocity,normal,distance);
        const auto mu=gasMolecularViscosity(p,result.trace.temperature,result.trace.Y);
        const EnergyReal conductivity=gasMolecularConductivity(p,temperature,Y);
        if(family==ugkwp::gaswall::WallFamily::WallFunction){
            // Same compressible Spalding/Jayatilleke law as an ordinary gas
            // wall. The material ledger uses positive heat INTO the gas.
            const auto slip=bulk.velocity-result.trace.velocity;
            const auto speed=mag(slip-normal*dot(slip,normal));
            PhysicalReal cp=0;
            for(int j=0;j<Ns;++j)cp+=Y[j]*speciesCp(p.species[j],temperature);
            if(!(distance>0 && conductivity>0 && cp>0 && mu>0 && p.sst.turbulentPrandtl>0))return false;
            const auto& ctl=p.gasScalarSolvers;
            const auto yT=ugkpwall::jayatillekeThermalYPlus(mu*cp/(conductivity*p.sst.turbulentPrandtl),
                p.sst.wallKappa,p.sst.wallE,p.diagnostics,-1,ctl.thermalMaximumIterations,ctl.thermalRelativeTolerance);
            const auto law=CompressibleWallFunction::evaluate({GpuReal(speed),GpuReal(1/distance),
                result.trace.rho,mu,GpuReal(conductivity),cp,p.sst.turbulentPrandtl,p.sst.wallKappa,p.sst.wallE,
                GpuReal(temperature),bulk.temperature,yT,true},ctl.spaldingMaximumIterations,ctl.spaldingTolerance);
            if(!law.thermal.valid)return false;
            result.traction=viscousTraction(gradient,normal,mu+result.trace.rho*law.momentum.nut);
            const auto h=law.thermal.conductivity/distance;
            result.conductiveHeatFlux=(-law.thermal.heatFlux+h*temperatureLow)/(1+h*p.material.gasContactResistance);
        }else{
            result.traction=viscousTraction(gradient,normal,mu);
            const EnergyReal conductance=conductivity>0?EnergyReal(1)/(distance/conductivity+EnergyReal(p.material.gasContactResistance)):0;
            result.conductiveHeatFlux=conductance*((temperature-EnergyReal(bulk.temperature))+temperatureLow);
        }
    }
    output=result;team.sync();return true;
}
struct SurfacePhysicsInput {
    GasWallClosureContext wallContext{};
    GasPrimitive bulk{};
    GasGradient gradient{};
    GasQ gasInventory{};
    SolidQ solid{}, solidBase{}, solidLocalRate{};
    bool hasSolid=false, useAcceptedFlux=false;
    bool ablating=true;
    PhysicalReal solidVolume=0, area=0, gasDistance=0, solidDistance=0;Real dt=0;
    Vec3 normal{};
    PhysicalVec3 baseVelocity{};
    PhysicalReal gasArea=0, solidArea=0, poreBoundaryArea=0;
    Vec3 gasNormal{}, solidNormal{};
    bool useSweptGeometry=false;
    Real gasSweptRate=0, solidSweptRate=0;
    Real sideMeshVolumeRate=0;
    PhysicalReal acceptedGasSpecies[Ns]{}, acceptedPoreSpecies[Ns]{}, acceptedPoreSweep[Ns]{}, acceptedCondensed[Nc]{};
    PhysicalReal acceptedPhaseMass=0;
};
// Keep unit-length and alignment tests in the precision of the mesh normals.
CHMT_HD inline Real surfaceNormalResidual(const SurfacePhysicsInput& in) {
    return maxValue(absValue(mag(in.normal)-1),maxValue(absValue(mag(in.gasNormal)-1),
        in.hasSolid ? absValue(mag(in.solidNormal)-1) : Real(0)));
}
struct SurfacePhysicsResult {
    GasPrimitive gasState{};
    PhysicalReal gasSpecies[Ns]{}, poreSpecies[Ns]{}, poreDarcy[Ns]{}, poreSweep[Ns]{}, condensed[Nc]{}, phaseMass=0;
    EnergyReal gasEnergy=0, poreEnergy=0, phaseEnergy=0;
    EnergyReal gasAdvective=0, gasConductive=0, gasPressureWork=0, gasViscousWork=0;
    EnergyReal phaseAdvective=0, phaseConductive=0, phasePressureWork=0, phaseViscousWork=0;
    EnergyReal topKineticAdvection=0, bottomKineticAdvection=0;
    EnergyReal topTemperature=0, topTemperatureLow=0, bottomTemperature=0;
    PhysicalReal solidSpeed=0, topSpeed=0;
    EnergyReal radiationFlux=0, thermalResidual=0;
    PhysicalReal gasWallSpeed=0, solidWallSpeed=0;
    Real solidRecessionResidual=0;
    PhysicalVec3 shear{}, gasShear{}, traction{};
};
CHMT_HD inline PhysicalReal surfaceDonorFraction(PhysicalReal available,PhysicalReal scale,PhysicalReal loss) {
    const PhysicalReal withdrawal=surfaceEnergyArithmetic::auditProduct(scale,loss);
    if(withdrawal<=available)return 1;
    return scale>=1?(available/scale)/loss:(available/loss)/scale;
}
struct SurfaceRootTrace {
    EnergyReal attempted=0;bool hasAttempt=false,hasCompleted=false;
    SurfacePhysicsResult completedState{};
};
CHMT_HD inline bool surfaceTemperatureConfiguration(const SurfacePhysicsInput& in,const PhysicsConfig& p) {
    for(int species=0;species<Ns;++species)if(!finite(p.species[species].R)||!(p.species[species].R>0)||!validSpecies(p.species[species]))
        return interfaceSpeciesModelFailure(p,(!finite(p.species[species].R)||p.species[species].R<=0)?p.species[species].R:static_cast<PhysicalReal>(p.species[species].model),species,(!finite(p.species[species].R)||p.species[species].R<=0)?p.species[species].R:PhysicalReal(0));
    const auto family=in.wallContext.family(p);
    if(family!=ugkwp::gaswall::WallFamily::LowRe && family!=ugkwp::gaswall::WallFamily::BoundaryLayer
        && !(family==ugkwp::gaswall::WallFamily::WallFunction && p.enableSst))
        return interfaceFailure(p,3862,static_cast<PhysicalReal>(family),-1,ugkp::diagnostics::Code::MissingOperator);
    if(family==ugkwp::gaswall::WallFamily::BoundaryLayer){
        const auto& config=p.wallModel;const auto& context=in.wallContext;
        if(p.material.gasContactResistance!=0)
            return interfaceFailure(p,3868,p.material.gasContactResistance,-1,ugkp::diagnostics::Code::MissingOperator);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&p.gasMode!=ugkwp::GasMode::SingleLegacy&&p.gasMode!=ugkwp::GasMode::MixtureFrozen
            &&p.gasMode!=ugkwp::GasMode::MixtureChemistry)
            return interfaceFailure(p,3869,static_cast<PhysicalReal>(p.gasMode),-1,ugkp::diagnostics::Code::MissingOperator);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&config.model!=ugkwp::gaswall::BoundaryLayerModel::ReactingSst
            &&config.model!=ugkwp::gaswall::BoundaryLayerModel::EquilibriumOde)
            return interfaceFailure(p,3863,static_cast<PhysicalReal>(config.model),-1,ugkp::diagnostics::Code::MissingOperator);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&(!context.workspace||(context.workspaceCapacity!=24&&context.workspaceCapacity!=48&&context.workspaceCapacity!=128)))
            return interfaceFailure(p,3864,context.workspaceCapacity,-1,ugkp::diagnostics::Code::MissingOperator);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&(config.nodes<2||config.nodes>context.workspaceCapacity))
            return interfaceFailure(p,3865,config.nodes,-1,ugkp::diagnostics::Code::InvalidIndex,context.workspaceCapacity);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&p.gasMode==ugkwp::GasMode::MixtureChemistry){
            const GasThermoAdapter<Ns> thermo(p.species);
            const auto mechanism=ugkwp::validateGasMechanismView(thermo.view(),context.mechanism);
            if(mechanism.code!=ugkwp::ChemistryCode::Success)
                return interfaceFailure(p,3866,mechanism.reaction,-1,ugkp::diagnostics::Code::MissingOperator);
        }
    }
    if(p.material.enableSurfaceReactions&&(p.material.nSurfaceReactions<0||p.material.nSurfaceReactions>Nr))
        return interfaceFailure(p,3867,p.material.nSurfaceReactions,-1,ugkp::diagnostics::Code::InvalidIndex,Nr);
    return true;
}
CHMT_HD inline EnergyReal surfaceThermalFluxTolerance(const SurfacePhysicsInput& in,const PhysicsConfig& p,const SurfacePhysicsResult& result) {
    const EnergyReal scale=surfaceEnergyArithmetic::auditAdd(surfaceEnergyArithmetic::auditAdd(absValue(result.gasEnergy),absValue(result.poreEnergy)),
        surfaceEnergyArithmetic::auditAdd(absValue(result.phaseEnergy),absValue(result.radiationFlux)));
    const EnergyReal relative=std::is_same_v<EnergyReal,Real>?p.tolerances.relativeEnergy:surfaceRelativeEnergyTolerance(p);
    const EnergyReal relativeFluxTolerance=relative==0?EnergyReal(0):
        (scale==std::numeric_limits<EnergyReal>::infinity()?scale:surfaceEnergyArithmetic::auditProduct(relative,scale));
    return surfaceEnergyArithmetic::auditAdd(surfaceEnergyArithmetic::auditQuotientProduct(p.tolerances.absoluteEnergy,
        in.area,(in.dt>0?EnergyReal(in.dt):EnergyReal(1))),relativeFluxTolerance);
}


template<class Evaluation,class=void> struct HasSurfaceTemperatureOffset:std::false_type {};
template<class Evaluation> struct HasSurfaceTemperatureOffset<Evaluation,std::void_t<decltype(&Evaluation::evaluateOffset)>>:std::true_type {};
CHMT_HD inline EnergyReal surfaceRootTemperatureTolerance(const PhysicsConfig& p,EnergyReal T){
    const EnergyReal requestedTemperatureTolerance=surfaceEnergyArithmetic::auditTolerance(EnergyReal(p.tolerances.absoluteTemperature),EnergyReal(p.tolerances.relativeTemperature),T);
    if constexpr(std::is_same_v<EnergyReal,Real>)return requestedTemperatureTolerance;
    return finite(requestedTemperatureTolerance)&&requestedTemperatureTolerance>=0?maxValue(requestedTemperatureTolerance,EnergyReal(8)*std::numeric_limits<EnergyReal>::epsilon()*absValue(T)):requestedTemperatureTolerance;
}
#include "ablation/SurfaceRootSearch.inc"
struct SurfacePacketIdentity {
    std::uint64_t step=0, geometry=0, face=0;
    int stage=0, gasCell=-1, solidCell=-1;
};
CHMT_HD inline ExchangePacket surfacePacketIdentity(ExchangeKind kind, const SurfacePacketIdentity& id) {
    ExchangePacket packet;
    packet.kind=kind; packet.step=id.step; packet.geometry=id.geometry;
    packet.face=id.face; packet.stage=id.stage;
    if (requiredConsumers(kind)&ConsumeGas) packet.gasCell=id.gasCell;
    if (requiredConsumers(kind)&ConsumeSolid) packet.solidCell=id.solidCell;
    return packet;
}
}
#endif

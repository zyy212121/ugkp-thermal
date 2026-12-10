#ifndef CHMT_ABLATION_INTERFACEMATH_H
#define CHMT_ABLATION_INTERFACEMATH_H
#include "gpu/OrderedBisectionProbe.H"
#include "materials/Reaction.H"
#include "coupling/ExchangeLedger.H"
#include "gpu/CommonGasTraction.H"
#include "../../../common/gasWall/WallModel.H"
#include "ablation/SurfaceRootOffset.H"
namespace chmt {
CHMT_HD inline bool interfaceFailure(const PhysicsConfig& p,unsigned site,Real value,int component=-1,
    ugkp::diagnostics::Code code=ugkp::diagnostics::Code::InvalidPhysicalState,Real reference=0) {
    using namespace ugkp::diagnostics;
    if(p.diagnostics)recordFatal(p.diagnostics,makeRecord(finite(value)?code:Code::NonFinite,site,38,0,
        EntityKind::Face,-1,component,value,reference,0,Quantity::Accuracy));
    return false;
}



CHMT_HD inline bool surfacePressureFailure(const PhysicsConfig& p,Real pressure) {
    return interfaceFailure(p,3844,pressure);
}
CHMT_HD inline void surfaceCompositionWarning(const PhysicsConfig& p,Real change,Real tolerance) {
    reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3803,change,tolerance);
}
CHMT_HD inline bool surfaceEnergyFailure(const PhysicsConfig& p,Real residual,Real phaseEnergy) {
    return interfaceFailure(p,3847,residual,-1,ugkp::diagnostics::Code::NonFinite,phaseEnergy);
}
CHMT_HD inline bool surfaceGeometryFailure(const PhysicsConfig& p,Real area,Real distance) {
    return interfaceFailure(p,3826,area,-1,ugkp::diagnostics::Code::InvalidPhysicalState,distance);
}
CHMT_HD inline void surfaceNormalWarning(const PhysicsConfig& p,Real residual) {
    reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3827,residual,1e-12);
}
CHMT_HD inline void surfaceAreaWarning(const PhysicsConfig& p,Real areaResidual,Real normalResidual) {
    reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3828,areaResidual,normalResidual);
}

CHMT_HD inline Real interfacePartialPressure(Real pressure, const Real* Y,
    const PhysicsConfig& p, int species) {
    Real R=0;
    for (int s=0; s<Ns; ++s) R+=Y[s]*p.species[s].R;
    return R>0 ? pressure*Y[species]*p.species[species].R/R : undefinedValue();
}
#include "InterfaceCompositionArithmetic.H"


template<bool Report>
CHMT_HD inline bool compositionInputFailure(const PhysicsConfig& p,Real value,int component=-1) {
    if(Report)return interfaceFailure(p,3840,value,component);
    return false;
}
template<bool Report>
CHMT_HD inline bool compositionArithmeticFailure(const PhysicsConfig& p,Real value,int component=-1) {
    if(Report)return interfaceFailure(p,3841,value,component,ugkp::diagnostics::Code::NonFinite);
    return false;
}
CHMT_HD inline bool compositionConfigurationFailure(const PhysicsConfig& p,Real value,int component=-1,
    ugkp::diagnostics::Code code=ugkp::diagnostics::Code::InvalidPhysicalState) {
    return interfaceFailure(p,3842,value,component,code);
}


struct CompositionResidualInputs {
    Real gasR[Ns]{},totalFlux=0;
};
template<bool Report>
CHMT_HD inline bool prepareCompositionResidual(const Real* bulk,const Real* Js,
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
        return compositionArithmeticFailure<Report>(p,HUGE_VAL,-1);
    return true;
}
template<bool Report>
CHMT_HD inline bool compositionResidualPolicy(const Real* Y,const Real* bulk,const Real* Js,
    Real pressure,Real T,Real distance,const PhysicsConfig& p,Real* residual,Real* jacobian,
    const CompositionResidualInputs* prepared=nullptr) {
    using namespace composition_detail;
    Real localGasR[Ns]{},R=0,J=prepared?prepared->totalFlux:0,S=0,a[Ns]{},difference[Ns]{};
    const Real* gasR=prepared?prepared->gasR:localGasR;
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
        return compositionArithmeticFailure<Report>(p,HUGE_VAL,-1);
    const Real denominators[]={R,pressure,T,distance};
    for(int component=0;component<4;++component)
        if(!finite(denominators[component])||!(denominators[component]>0))
            return compositionInputFailure<Report>(p,denominators[component],component);
    DiffusionState diffusionState(pressure,T,distance,R);
    for(int i=0;i<Ns;++i){

        if(!diffusionState.scale(gasMolecularDiffusivity(p,i,T,pressure),a[i])
            ||!sumFinite(Y[i],-bulk[i],difference[i]))
            return compositionArithmeticFailure<Report>(p,HUGE_VAL,i);
        Real term=0;
        if(!productFinite(a[i],difference[i],term)||!sumFinite(S,term,S))
            return compositionArithmeticFailure<Report>(p,HUGE_VAL,i);
    }
    for(int i=0;i<Ns;++i){
        Real first=0,second=0,diffusion=0,advective=0,value=0;
        if(!productFinite(a[i],difference[i],first)||!productFinite(Y[i],S,second)
            ||!sumFinite(first,-second,diffusion)||!productFinite(J,Y[i],advective)
            ||!sumFinite(advective,diffusion,value)||!sumFinite(value,-Js[i],residual[i]))
            return compositionArithmeticFailure<Report>(p,HUGE_VAL,i);
        if(jacobian)for(int j=0;j<Ns;++j){
            Real diagonal=0,off=0,ratio=0,thermo=0;
            if(i==j && (!sumFinite(J,a[i],diagonal)||!sumFinite(diagonal,-S,diagonal)))
                return compositionArithmeticFailure<Report>(p,HUGE_VAL,i);
            bool thermoFinite=productFinite(diffusion,gasR[j],thermo)&&quotientFinite(thermo,R,thermo);
            if(!thermoFinite)thermoFinite=quotientFinite(gasR[j],R,ratio)&&productFinite(diffusion,ratio,thermo);
            if(!productFinite(Y[i],a[j],off)||!thermoFinite||!sumFinite(diagonal,-off,value)
                ||!sumFinite(value,-thermo,jacobian[i*Ns+j]))
                return compositionArithmeticFailure<Report>(p,HUGE_VAL,i);
        }
    }
    return true;
}
CHMT_HD inline bool compositionResidual(const Real* Y,const Real* bulk,const Real* Js,
    Real pressure,Real T,Real distance,const PhysicsConfig& p,Real* residual,Real* jacobian) {
    return compositionResidualPolicy<true>(Y,bulk,Js,pressure,T,distance,p,residual,jacobian);
}
#include "InterfaceComposition.H"
CHMT_HD inline bool interfaceComposition(const Real* Js,const Real* suppliedBulk,
    Real pressure,Real T,Real distance,const PhysicsConfig& p,
    Real absoluteFluxTolerance,Real* out) {
 Real bulk[Ns]{},J=0,scale=0,sum=0,maxD=0;
 CompositionResidualInputs inputs;
 const Real denominators[]={pressure,T,distance};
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
 if(!closeEnough(sum,1,1e-13,p.tolerances.relativeMass))
  reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3806,sum-1,0);
 Real relativeScale=0;for(int i=0;i<Ns;++i)if(scale>0)relativeScale+=absValue(Js[i]/scale);
 Real tolerance=0,relative=0;
 if(!composition_detail::productFinite(p.tolerances.relativeMass,relativeScale,relative)
     ||!composition_detail::productFinite(relative,scale,relative)
     ||!composition_detail::sumFinite(absoluteFluxTolerance,relative,tolerance))tolerance=HUGE_VAL;
 inputs.totalFlux=J;
 if(maxD==0)return composition_detail::linearComposition(Js,bulk,J,pressure,T,distance,p,tolerance,out,nullptr,&inputs);
 return composition_detail::scalarSolve(Js,bulk,pressure,T,distance,p,tolerance,out,nullptr,&inputs);
}


CHMT_HD inline bool interfaceSpeciesModelFailure(const PhysicsConfig& p,Real value,
    int component,Real reference=0) {
    return interfaceFailure(p,3843,value,component,
        ugkp::diagnostics::Code::MissingOperator,reference);
}
CHMT_HD inline bool makeInterfacePrimitive(const Real* suppliedY, Real T, Real pressure,
    Vec3 tangentialVelocity, Vec3 normal, Real normalSpeed, Real J,
    const PhysicsConfig& p, GasPrimitive& out,bool* numericalFailure=nullptr) {
    (void)numericalFailure;
    Real Y[Ns]{};
    for(int species=0;species<Ns;++species){Y[species]=suppliedY[species];
        if(!clipPhysicsMassFraction(p,Y[species],3809,species))return false;}
    Real R=0, cv=0, sum=0;
    const GasThermoAdapter<Ns> thermo(p.species);
    const auto thermoView=thermo.view(p.diagnostics);
    for (int s=0; s<Ns; ++s) {
        if(!finite(p.species[s].R)||!(p.species[s].R>0)||!validSpecies(p.species[s]))return interfaceSpeciesModelFailure(p,
            (!finite(p.species[s].R)||p.species[s].R<=0)?p.species[s].R:static_cast<Real>(p.species[s].model),s,p.species[s].R);
        if(!finite(Y[s])||Y[s]<0)return interfaceFailure(p,3856,Y[s],s);
        if(!finite(T)||T<=0)return interfaceFailure(p,3857,T,-1);
        R+=Y[s]*p.species[s].R;
        cv+=Y[s]*ugkwp::speciesCv(s,T,thermoView);
        sum+=Y[s];
    }
    if(!finite(cv)||cv<=0){using namespace ugkp::diagnostics;
        if(p.diagnostics)recordFatal(p.diagnostics,makeRecord(finite(cv)?Code::InvalidPhysicalState:Code::NonFinite,
            3861,38,0,EntityKind::Face,-1,-1,cv,T,0,Quantity::HeatCapacity));return false;}
    if(!finite(sum)||!finite(pressure)||!finite(R)||pressure<=0||R<=0)return false;
    if(!closeEnough(sum,1,1e-13,p.tolerances.relativeMass))
        reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3817,sum-1,0);
    GasPrimitive state;
    state.temperature=T; state.pressure=pressure; state.rho=pressure/(R*T);
    state.velocity=tangentialVelocity-normal*dot(tangentialVelocity,normal)
        +normal*(normalSpeed+J/state.rho);
    state.soundSpeed=::sqrt((1+R/cv)*R*T);
    for (int s=0; s<Ns; ++s) state.Y[s]=Y[s];
    if ((!finite(state.velocity) || !finite(state.rho) || state.rho<=0)) return false;
    out=state; return true;
}


struct GasWallClosureContext {
    ugkwp::GasMechanismView<Real,Ns> mechanism{};
    ugkwp::gaswall::WallMatchingState<Real,Ns> matching{};
    ugkwp::gaswall::WallOwnerQuadrature<Real> quadrature{};


    Real matchingPressure=0,mechanicalPressure=0,matchingDistance=0,ownerDistance=0;
    void* workspace=nullptr;int workspaceCapacity=48;
    ugkwp::gaswall::WallStatus* failureStatus=nullptr;

    ugkwp::gaswall::WallOutput<Real,Ns>* teamOutput=nullptr;
    ugkp::diagnostics::DeviceContext* teamDiagnostics=nullptr;
    const PhysicsConfig* quietPhysics=nullptr;
};
struct InterfaceGasClosure {
    GasPrimitive trace{};Vec3 traction{};Real conductiveHeatFlux=0;
    ugkwp::gaswall::WallExchangeOutput<Real,Ns> layer{};
};
template<class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool evaluateInterfaceGasClosure(const GasPrimitive& bulk,const GasGradient& inputGradient,
    Real temperature,Real distance,Vec3 velocity,Vec3 normal,Real normalSpeed,
    const Real* species,Real fluxTolerance,const PhysicsConfig& p,
    const GasWallClosureContext& context,InterfaceGasClosure& output,bool* numericalFailure=nullptr,
    const Team& team=Team{},Real temperatureLow=0) {
    InterfaceGasClosure result;
    if(p.wallModel.family==ugkwp::gaswall::WallFamily::BoundaryLayer){
        if((p.material.gasContactResistance!=0))return false;
        const GasThermoAdapter<Ns> thermo(p.species);
        ugkwp::gaswall::WallInput<Real,Ns> input;
        input.pressure=context.matchingPressure;input.temperature=temperature;
        input.prescribedTemperatureLow=temperatureLow;
        input.matchingDistance=context.matchingDistance;input.ownerDistance=context.ownerDistance;
        input.matching=context.matching;input.quadrature=context.quadrature;
        input.model.thermo=thermo.view();
        input.diagnostics=p.diagnostics;
        if(context.teamOutput)input.diagnostics=team.broadcast(p.diagnostics!=nullptr)?context.teamDiagnostics:nullptr;
        input.model.thermo.diagnostics=input.diagnostics;
        Real elements[Ns*Ne]{};input.model.thermo.elementCount=p.nElements;input.model.thermo.elementComposition=elements;
        for(int s=0;s<Ns;++s)for(int e=0;e<p.nElements;++e)elements[s*p.nElements+e]=p.species[s].element[e]*thermo.data[s].molarMass;
        input.model.mechanism=context.mechanism;input.model.mode=p.gasMode;
        input.model.molecularViscosity=molecularTransportView(p);input.model.viscosity=p.gasViscosity;input.model.conductivity=p.gasConductivity;input.model.molecularPrandtl=p.gasTransportCoefficients.prandtlSpecies>=0?Real(1):Real(0);
        auto& coefficients=input.model.sstCoefficients;const auto& sst=p.sst;
        coefficients.a1=sst.a1;coefficients.betaStar=sst.betaStar;coefficients.beta1=sst.beta1;coefficients.beta2=sst.beta2;
        coefficients.gamma1=sst.gamma1;coefficients.gamma2=sst.gamma2;coefficients.alphaK1=sst.sigmaK1;coefficients.alphaK2=sst.sigmaK2;
        coefficients.alphaOmega1=sst.sigmaOmega1;coefficients.alphaOmega2=sst.sigmaOmega2;coefficients.c1=sst.productionLimit;
        velocity=velocity-normal*dot(velocity,normal)+normal*normalSpeed;
        input.velocity[0]=velocity.x;input.velocity[1]=velocity.y;input.velocity[2]=velocity.z;
        input.normal[0]=normal.x;input.normal[1]=normal.y;input.normal[2]=normal.z;
        for(int s=0;s<Ns;++s){input.massFlux[s]=species[s];input.model.diffusivity[s]=p.gasDiffusivity[s];}
        auto config=p.wallModel;config.enableSst=p.enableSst;
        config.turbulentPrandtl=p.sst.turbulentPrandtl;config.turbulentSchmidt=p.sst.turbulentSchmidt;
        ugkwp::gaswall::WallStatus status;
        ugkwp::gaswall::WallOutput<Real,Ns> localLayer;
        auto& solvedLayer=context.teamOutput?*context.teamOutput:localLayer;
        bool accepted=false;
        if(config.model==ugkwp::gaswall::BoundaryLayerModel::ConstantTransport)
        {
            if(team.leader())accepted=ugkwp::gaswall::evaluateConstantTransportWall(input,config,solvedLayer,status);
            accepted=team.broadcast(accepted);
        }
        else if(context.workspace){
            if(context.workspaceCapacity==24)accepted=ugkwp::gaswall::evaluateWallModelWithTeam(input,config,*static_cast<ugkwp::gaswall::WallWorkspace<Real,Ns,24>*>(context.workspace),solvedLayer,status,team);
            else if(context.workspaceCapacity==48)accepted=ugkwp::gaswall::evaluateWallModelWithTeam(input,config,*static_cast<ugkwp::gaswall::WallWorkspace<Real,Ns,48>*>(context.workspace),solvedLayer,status,team);
            else if(context.workspaceCapacity==128)accepted=ugkwp::gaswall::evaluateWallModelWithTeam(input,config,*static_cast<ugkwp::gaswall::WallWorkspace<Real,Ns,128>*>(context.workspace),solvedLayer,status,team);
        }
        if(!accepted){if(numericalFailure)*numericalFailure=false;if(team.leader()&&context.failureStatus)*context.failureStatus=status;return false;}
        result.layer=solvedLayer;
        Real mass=0;for(int s=0;s<Ns;++s)mass+=species[s];
        if(!makeInterfacePrimitive(result.layer.traceMassFraction,temperature,input.pressure,velocity,normal,
            normalSpeed,mass,p,result.trace,numericalFailure))return false;
        result.traction={result.layer.traction[0],result.layer.traction[1],result.layer.traction[2]};
        result.conductiveHeatFlux=result.layer.conductiveHeatFlux;
    }else{


        if((p.wallModel.family!=ugkwp::gaswall::WallFamily::LowRe))return false;
        Real Y[Ns]{},mass=0;for(int s=0;s<Ns;++s)mass+=species[s];
        if(!interfaceComposition(species,bulk.Y,bulk.pressure,temperature,distance,p,fluxTolerance,Y)
            ||!makeInterfacePrimitive(Y,temperature,bulk.pressure,velocity,normal,normalSpeed,mass,p,result.trace,numericalFailure))return false;
        GasGradient gradient=inputGradient;const Vec3 difference=bulk.velocity-result.trace.velocity;
        gradient.velocity[0]+=normal*(difference.x/distance-dot(gradient.velocity[0],normal));
        gradient.velocity[1]+=normal*(difference.y/distance-dot(gradient.velocity[1],normal));
        gradient.velocity[2]+=normal*(difference.z/distance-dot(gradient.velocity[2],normal));
        result.traction=viscousTraction(gradient,normal,gasMolecularViscosity(p,result.trace.temperature,result.trace.Y),0);
        const Real conductivity=gasMolecularConductivity(p,temperature,Y);
        const Real conductance=conductivity>0?1/(distance/conductivity+p.material.gasContactResistance):0;
        result.conductiveHeatFlux=conductance*((temperature-bulk.temperature)+temperatureLow);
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
    Real solidVolume=0, area=0, gasDistance=0, solidDistance=0, dt=0;
    Vec3 normal{}, baseVelocity{};
    Real gasArea=0, solidArea=0;
    Vec3 gasNormal{}, solidNormal{};
    bool useSweptGeometry=false;
    Real gasSweptRate=0, solidSweptRate=0;
    Real sideMeshVolumeRate=0;
    Real acceptedGasSpecies[Ns]{}, acceptedPoreSpecies[Ns]{}, acceptedPoreSweep[Ns]{}, acceptedCondensed[Nc]{};
    Real acceptedPhaseMass=0;
};
// Keep unit-length and alignment tests in the precision of the mesh normals.
CHMT_HD inline Real surfaceNormalResidual(const SurfacePhysicsInput& in) {
    return maxValue(absValue(mag(in.normal)-1),maxValue(absValue(mag(in.gasNormal)-1),
        in.hasSolid ? absValue(mag(in.solidNormal)-1) : Real(0)));
}
struct SurfacePhysicsResult {
    GasPrimitive gasState{};
    Real gasSpecies[Ns]{}, poreSpecies[Ns]{}, poreDarcy[Ns]{}, poreSweep[Ns]{}, condensed[Nc]{}, phaseMass=0;
    Real gasEnergy=0, poreEnergy=0, phaseEnergy=0;
    Real gasAdvective=0, gasConductive=0, gasPressureWork=0, gasViscousWork=0;
    Real phaseAdvective=0, phaseConductive=0, phasePressureWork=0, phaseViscousWork=0;
    Real topKineticAdvection=0, bottomKineticAdvection=0;
    Real topTemperature=0, topTemperatureLow=0, bottomTemperature=0, solidSpeed=0, topSpeed=0;
    Real radiationFlux=0, thermalResidual=0;
    Real gasWallSpeed=0, solidWallSpeed=0;
    Real solidRecessionResidual=0;
    Vec3 shear{}, gasShear{}, traction{};
};
CHMT_HD inline Real surfaceDonorFraction(Real available,Real scale,Real loss) {
    const Real withdrawal=auditProduct(scale,loss);
    if(withdrawal<=available)return 1;
    return scale>=1?(available/scale)/loss:(available/loss)/scale;
}
struct SurfaceRootTrace {
    Real attempted=0;bool hasAttempt=false,hasCompleted=false;
    SurfacePhysicsResult completedState{};
};
CHMT_HD inline bool surfaceTemperatureConfiguration(const SurfacePhysicsInput& in,const PhysicsConfig& p) {
    for(int species=0;species<Ns;++species)if(!finite(p.species[species].R)||!(p.species[species].R>0)||!validSpecies(p.species[species]))
        return interfaceSpeciesModelFailure(p,(!finite(p.species[species].R)||p.species[species].R<=0)?p.species[species].R:static_cast<Real>(p.species[species].model),species,(!finite(p.species[species].R)||p.species[species].R<=0)?p.species[species].R:Real(0));
    if(p.wallModel.family!=ugkwp::gaswall::WallFamily::LowRe&&p.wallModel.family!=ugkwp::gaswall::WallFamily::BoundaryLayer)
        return interfaceFailure(p,3862,static_cast<Real>(p.wallModel.family),-1,ugkp::diagnostics::Code::MissingOperator);
    if(p.wallModel.family==ugkwp::gaswall::WallFamily::BoundaryLayer){
        const auto& config=p.wallModel;const auto& context=in.wallContext;
        if(p.material.gasContactResistance!=0)
            return interfaceFailure(p,3868,p.material.gasContactResistance,-1,ugkp::diagnostics::Code::MissingOperator);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&p.gasMode!=ugkwp::GasMode::SingleLegacy&&p.gasMode!=ugkwp::GasMode::MixtureFrozen
            &&p.gasMode!=ugkwp::GasMode::MixtureChemistry)
            return interfaceFailure(p,3869,static_cast<Real>(p.gasMode),-1,ugkp::diagnostics::Code::MissingOperator);
        if(config.model!=ugkwp::gaswall::BoundaryLayerModel::ConstantTransport
            &&config.model!=ugkwp::gaswall::BoundaryLayerModel::ReactingSst
            &&config.model!=ugkwp::gaswall::BoundaryLayerModel::EquilibriumOde)
            return interfaceFailure(p,3863,static_cast<Real>(config.model),-1,ugkp::diagnostics::Code::MissingOperator);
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
CHMT_HD inline Real surfaceThermalFluxTolerance(const SurfacePhysicsInput& in,const PhysicsConfig& p,const SurfacePhysicsResult& result) {
    const Real scale=auditAdd(auditAdd(absValue(result.gasEnergy),absValue(result.poreEnergy)),
        auditAdd(absValue(result.phaseEnergy),absValue(result.radiationFlux)));
    const Real relativeFluxTolerance=p.tolerances.relativeEnergy==0?Real(0):
        (scale==std::numeric_limits<Real>::infinity()?scale:auditProduct(p.tolerances.relativeEnergy,scale));
    return auditAdd(auditQuotientProduct(p.tolerances.absoluteEnergy,
        in.area,(in.dt>0?in.dt:Real(1))),relativeFluxTolerance);
}


template<class Team,class=void> struct SurfaceProbeExecution {static constexpr int count=1,depth=1;};
template<class Team> struct SurfaceProbeExecution<Team,std::void_t<decltype(Team::probeCount)>> {static constexpr int count=Team::probeCount,depth=Team::probeDepth;};
template<class Evaluation,class=void> struct SurfaceBisectionProbeType {using type=ugkp::gpu::OrderedBisectionProbe<Real,1>;};
template<class Evaluation> struct SurfaceBisectionProbeType<Evaluation,std::void_t<typename Evaluation::BisectionProbes>> {using type=typename Evaluation::BisectionProbes;};
template<class Evaluation,class=void> struct HasSurfaceBisectionBatch:std::false_type {};
template<class Evaluation> struct HasSurfaceBisectionBatch<Evaluation,std::void_t<decltype(&Evaluation::evaluateBisection)>>:std::true_type {};
template<class Evaluation,class=void> struct HasSurfaceTemperatureOffset:std::false_type {};
template<class Evaluation> struct HasSurfaceTemperatureOffset<Evaluation,std::void_t<decltype(&Evaluation::evaluateOffset)>>:std::true_type {};
template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool bisectFeasibleSurfaceImpl(const SurfacePhysicsInput& in, const PhysicsConfig& p,
    const PhysicsConfig& trialPhysics,const MaterialPrimitive& material, Real lo, Real hi,
    SurfacePhysicsResult left, SurfacePhysicsResult right, SurfacePhysicsResult& out,SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,
    const Team& team=Team{}) {
    if ((left.thermalResidual>0)==(right.thermalResidual>0)
        && left.thermalResidual!=0 && right.thermalResidual!=0) return false;
    if (left.thermalResidual==0) { out=left; return true; }
    if (right.thermalResidual==0) { out=right; return true; }
    typename SurfaceBisectionProbeType<Evaluation>::type probes;
    for (int iteration=0; iteration<p.numerics.surface.thermalMaximumIterations; ++iteration) {
        const Real T=0.5*(lo+hi);
        SurfacePhysicsResult candidate;
        if(Track){trace->attempted=T;trace->hasAttempt=true;}
        bool valid=false;
        if constexpr(HasSurfaceBisectionBatch<Evaluation>::value)
            valid=Evaluation::evaluateBisection(in,trialPhysics,material,lo,hi,probes,candidate,numericalFailure);
        else valid=Evaluation::evaluate(in,trialPhysics,material,T,false,candidate,numericalFailure);
        if(!valid)return false;
        if(Track){trace->completedState=candidate;trace->hasCompleted=true;}
        const Real fluxTolerance=surfaceThermalFluxTolerance(in,p,candidate);
        const Real temperatureTolerance=auditTolerance(p.tolerances.absoluteTemperature,p.tolerances.relativeTemperature,T);
        if (absValue(candidate.thermalResidual)<=fluxTolerance
            && (hi-lo<=temperatureTolerance || candidate.thermalResidual==0)) {
            out=candidate; return true;
        }
        if (T==lo || T==hi || iteration+1==p.numerics.surface.thermalMaximumIterations) {
            if constexpr(HasSurfaceTemperatureOffset<Evaluation>::value){
                if((T==lo||T==hi)&&Evaluation::supportsOffset(p)){
                    auto evaluate=[&](auto value,SurfacePhysicsResult& result){
                        return Evaluation::evaluateOffset(in,trialPhysics,material,value,result,numericalFailure);
                    };
                    auto tolerance=[&](const SurfacePhysicsResult& result){return surfaceThermalFluxTolerance(in,p,result);};
                    bool converged=false;
                    if(!refineSurfaceRootOffset(lo,hi,left.thermalResidual,temperatureTolerance,
                        p.numerics.surface.thermalMaximumIterations-iteration-1,converged,candidate,evaluate,tolerance))return false;
                    if(Track){trace->completedState=candidate;trace->hasCompleted=true;}
                    if(converged){out=candidate;return true;}
                }
            }
            if(team.leader())reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3804,
                candidate.thermalResidual,surfaceThermalFluxTolerance(in,p,candidate));
            out=candidate;return true;
        }
        if ((candidate.thermalResidual>0)==(left.thermalResidual>0)) { lo=T; left=candidate; }
        else { hi=T; right=candidate; }
    }
    return false;
}
template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool findFeasibleSurfaceRootImpl(const SurfacePhysicsInput& in, const PhysicsConfig& p,
    const PhysicsConfig& trialPhysics,
    const MaterialPrimitive& material, Real lo, Real hi, SurfacePhysicsResult& out,SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,
    const Team& team=Team{}) {
    if (!(hi>lo)) return false;
    const Real preferred=maxValue(lo,minValue(hi,material.temperature));
    bool configured=false;
    if(team.leader())configured=surfaceTemperatureConfiguration(in,p);
    if(!team.broadcast(configured))return false;
    auto trialInput=in;trialInput.wallContext.failureStatus=nullptr;
    SurfacePhysicsResult seed;
    if(Track){trace->attempted=preferred;trace->hasAttempt=true;}
    const bool seedValid=Evaluation::evaluate(trialInput,trialPhysics,material,preferred,false,seed,numericalFailure);
    if(Track&&seedValid){trace->completedState=seed;trace->hasCompleted=true;}





    const Real seedTolerance=std::numeric_limits<Real>::epsilon()*surfaceThermalFluxTolerance(in,p,seed);
    if(seedValid&&(seed.thermalResidual==0||absValue(seed.thermalResidual)<=seedTolerance)){
        out=seed;return true;
    }
    SurfacePhysicsResult last=seed;bool hasValid=seedValid;


    for (int subdivisions=p.numerics.surface.initialSubdivisions; subdivisions>0 && subdivisions<=p.numerics.surface.maximumSubdivisions;) {
        SurfacePhysicsResult previous;
        Real previousT=lo;
        bool previousValid=false;
        for (int i=0; i<=subdivisions; ++i) {
            const Real gridT=lo+(hi-lo)*static_cast<Real>(i)/subdivisions;
            const bool insert=i>0 && preferred>lo+(hi-lo)*(i-1)/subdivisions && preferred<gridT;
            for (int part=0; part<(insert ? 2 : 1); ++part) {
                const Real T=insert && part==0 ? preferred : gridT;
                SurfacePhysicsResult current;
                if(Track){trace->attempted=T;trace->hasAttempt=true;}
                const bool valid=Evaluation::evaluate(trialInput,trialPhysics,material,T,false,current,numericalFailure);
                            if(!valid){previousValid=false;continue;}
                last=current;hasValid=true;
                if(Track){trace->completedState=current;trace->hasCompleted=true;}
                if (current.thermalResidual==0) { out=current; return true; }
                if (valid && previousValid
                    && (current.thermalResidual>0)!=(previous.thermalResidual>0)) {
                    SurfacePhysicsResult root;
                    if(!bisectFeasibleSurfaceImpl<Track,Evaluation>(trialInput,p,trialPhysics,material,previousT,T,previous,current,root,trace,numericalFailure,team)){
                        if(team.broadcast(ugkp::diagnostics::hasFatal(p.diagnostics)))return false;
                        previousValid=false;continue;}
                    out=root;return true;
                }
                previousValid=valid;
                if (valid) { previous=current; previousT=T; }
            }
        }
        const long long nextSubdivisions=static_cast<long long>(subdivisions)*p.numerics.surface.subdivisionGrowth;

        if(nextSubdivisions<=subdivisions || nextSubdivisions>p.numerics.surface.maximumSubdivisions)break;
        subdivisions=static_cast<int>(nextSubdivisions);
    }
    if(!hasValid){

        SurfacePhysicsResult failed;
        if(!Evaluation::evaluate(in,team.leader()?p:trialPhysics,material,preferred,false,failed,numericalFailure)){
            if(team.leader()&&!ugkp::diagnostics::hasFatal(p.diagnostics))interfaceFailure(p,3860,preferred);
            return false;
        }
        return false;
    }


    if(team.leader())reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3831,last.thermalResidual,0);
    out=last;return true;
}



template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool findFeasibleSurfaceRoot(const SurfacePhysicsInput& in,const PhysicsConfig& p,
    const MaterialPrimitive& material,Real lo,Real hi,SurfacePhysicsResult& out,
    SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,const Team& team=Team{}) {
    auto trialPhysics=p;
    trialPhysics.diagnostics=nullptr;trialPhysics.tolerances.diagnostics=nullptr;
    return findFeasibleSurfaceRootImpl<Track,Evaluation>(in,p,trialPhysics,material,
        lo,hi,out,trace,numericalFailure,team);
}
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

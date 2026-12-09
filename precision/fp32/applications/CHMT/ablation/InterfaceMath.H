#ifndef CHMT_ABLATION_INTERFACEMATH_H
#define CHMT_ABLATION_INTERFACEMATH_H
#include "gpu/OrderedBisectionProbe.H"
#include "materials/Reaction.H"
#include "coupling/ExchangeLedger.H"
#include "../../../common/gasNumerics/OpenFoamViscousFlux.cuh"
#include "../../../common/gasWall/WallModel.H"
#include "ablation/SurfaceRootOffset.H"
#include "../../../common/gasTransport/GasWallCast.H"
namespace chmt {
CHMT_HD inline PhysicalVec3 physicalVectorInput(Vec3 value){return toPhysical(value);}
CHMT_HD inline PhysicalVec3 physicalVectorInput(PhysicalVec3 value){return value;}
CHMT_HD inline EnergyReal surfaceEnergyDot(PhysicalVec3 a,PhysicalVec3 b) {
    return EnergyReal(a.x)*EnergyReal(b.x)+EnergyReal(a.y)*EnergyReal(b.y)+EnergyReal(a.z)*EnergyReal(b.z);
}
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
CHMT_HD inline void surfaceCompositionWarning(const PhysicsConfig& p,PhysicalReal change,PhysicalReal tolerance) {
    reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3803,change,tolerance);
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
  scale=energyArithmetic::maximum(scale,energyArithmetic::absolute(Js[i]));sum+=bulk[i];maxD=energyArithmetic::maximum(maxD,gasMolecularDiffusivity(p,i,T,pressure));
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
 PhysicalReal relativeScale=0;for(int i=0;i<Ns;++i)if(scale>0)relativeScale+=energyArithmetic::absolute(Js[i]/scale);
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
    state.soundSpeed=::sqrtf((EnergyReal(1)+R/cv)*R*T);
    for (int s=0; s<Ns; ++s) state.Y[s]=Y[s];
    if ((!finite(state.velocity) || !finite(state.rho) || state.rho<=0)) return false;
    out=state; return true;
}


struct SurfaceMolecularTransport {
    ugkwp::SutherlandSpecies<EnergyReal> species[Ns]{};
    ugkwp::PowerLawDiffusivity<EnergyReal> diffusion[Ns]{};
    EnergyReal ratio[Ns*Ns]{},denominator[Ns*Ns]{};
    ugkwp::MolecularViscosityView<EnergyReal> model{};
    CHMT_HD explicit SurfaceMolecularTransport(const PhysicsConfig& p) {
        const auto source=molecularTransportView(p);
        model.model=source.model;model.count=source.count;
        model.compositionSpecies=source.compositionSpecies;model.compositionTRef=source.compositionTRef;
        model.prandtlSpecies=source.prandtlSpecies;model.diffusionCount=source.diffusionCount;
        for(int j=0;j<3;++j){model.muCoefficients[j]=source.muCoefficients[j];model.sCoefficients[j]=source.sCoefficients[j];model.prandtlCoefficients[j]=source.prandtlCoefficients[j];}
        for(int j=0;j<Ns;++j){
            const auto& a=p.gasSutherland[j];auto& b=species[j];
            b.muRef=a.muRef;b.TRef=a.TRef;b.S=a.S;b.molarMass=a.molarMass;
            const auto& d=p.gasPowerLaw[j];auto& e=diffusion[j];
            e.DRef=d.DRef;e.TRef=d.TRef;e.pRef=d.pRef;e.temperatureExponent=d.temperatureExponent;e.pressureExponent=d.pressureExponent;
        }
        for(int j=0;j<Ns*Ns;++j){ratio[j]=p.gasMassRatioQuarter[j];denominator[j]=p.gasWilkeDenominator[j];}
        model.species=species;model.massRatioQuarter=ratio;model.wilkeDenominator=denominator;
        model.diffusion=source.diffusion?diffusion:nullptr;
    }
};
CHMT_HD inline ugkwp::gaswall::WallModelConfig<EnergyReal> surfaceWallModel(const PhysicsConfig& p) {
    auto config=ugkwp::castWallModelConfig<EnergyReal>(p.wallModel);
    config.turbulentPrandtl=p.sst.turbulentPrandtl;config.turbulentSchmidt=p.sst.turbulentSchmidt;
    config.enableSst=p.enableSst;return config;
}
CHMT_HD inline EnergyReal surfaceMolecularViscosity(const PhysicsConfig& p,EnergyReal T,const PhysicalReal* Y) {
    const SurfaceMolecularTransport transport(p);EnergyReal mass[Ns]{};
    for(int j=0;j<Ns;++j)mass[j]=EnergyReal(Y[j]);
    return ugkwp::molecularViscosity<Ns>(transport.model,EnergyReal(p.gasViscosity),T,mass);
}
CHMT_HD inline GasGradient surfaceVelocityGradient(const GasGradient& input,PhysicalVec3 bulk,PhysicalVec3 trace,PhysicalVec3 normal,EnergyReal distance) {
    GasGradient result=input;
    const EnergyReal difference[3]={EnergyReal(bulk.x)-EnergyReal(trace.x),EnergyReal(bulk.y)-EnergyReal(trace.y),EnergyReal(bulk.z)-EnergyReal(trace.z)};
    for(int d=0;d<3;++d){
        const EnergyReal correction=difference[d]/distance-surfaceEnergyDot(input.velocity[d],normal);
        result.velocity[d]={EnergyReal(input.velocity[d].x)+EnergyReal(normal.x)*correction,
            EnergyReal(input.velocity[d].y)+EnergyReal(normal.y)*correction,
            EnergyReal(input.velocity[d].z)+EnergyReal(normal.z)*correction};
    }
    return result;
}
CHMT_HD inline PhysicalVec3 surfaceViscousTraction(const GasGradient& gradient,PhysicalVec3 normal,EnergyReal viscosity) {
    using V=ugkptransport::Vector3T<EnergyReal>;
    const V n{normal.x,normal.y,normal.z};
    const V gx{gradient.velocity[0].x,gradient.velocity[0].y,gradient.velocity[0].z};
    const V gy{gradient.velocity[1].x,gradient.velocity[1].y,gradient.velocity[1].z};
    const V gz{gradient.velocity[2].x,gradient.velocity[2].y,gradient.velocity[2].z};
    const V gn{ugkptransport::dot(gx,n),ugkptransport::dot(gy,n),ugkptransport::dot(gz,n)};
    const auto traction=ugkptransport::openFoamNewtonianTraction(viscosity,n,gn,gx,gy,gz);
    return {traction.x,traction.y,traction.z};
}



struct GasWallClosureContext {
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
struct InterfaceGasClosure {
    GasPrimitive trace{};PhysicalVec3 traction{};EnergyReal conductiveHeatFlux=0;
    ugkwp::gaswall::WallExchangeOutput<EnergyReal,Ns> layer{};
};
template<class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool evaluateInterfaceGasClosure(const GasPrimitive& bulk,const GasGradient& inputGradient,
    EnergyReal temperature,EnergyReal distance,PhysicalVec3 velocity,PhysicalVec3 normal,EnergyReal normalSpeed,
    const PhysicalReal* species,PhysicalReal fluxTolerance,const PhysicsConfig& p,
    const GasWallClosureContext& context,InterfaceGasClosure& output,bool* numericalFailure=nullptr,
    const Team& team=Team{},EnergyReal temperatureLow=0) {
    InterfaceGasClosure result;
    if(p.wallModel.family==ugkwp::gaswall::WallFamily::BoundaryLayer){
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
        const SurfaceMolecularTransport transport(p);input.model.molecularViscosity=transport.model;input.model.viscosity=p.gasViscosity;input.model.conductivity=p.gasConductivity;input.model.molecularPrandtl=p.gasTransportCoefficients.prandtlSpecies>=0?PhysicalReal(1):PhysicalReal(0);
        auto& coefficients=input.model.sstCoefficients;const auto& sst=p.sst;
        coefficients.a1=sst.a1;coefficients.betaStar=sst.betaStar;coefficients.beta1=sst.beta1;coefficients.beta2=sst.beta2;
        coefficients.gamma1=sst.gamma1;coefficients.gamma2=sst.gamma2;coefficients.alphaK1=sst.sigmaK1;coefficients.alphaK2=sst.sigmaK2;
        coefficients.alphaOmega1=sst.sigmaOmega1;coefficients.alphaOmega2=sst.sigmaOmega2;coefficients.c1=sst.productionLimit;
        const EnergyReal correction=normalSpeed-surfaceEnergyDot(velocity,normal);
        velocity={EnergyReal(velocity.x)+EnergyReal(normal.x)*correction,
            EnergyReal(velocity.y)+EnergyReal(normal.y)*correction,EnergyReal(velocity.z)+EnergyReal(normal.z)*correction};
        input.velocity[0]=velocity.x;input.velocity[1]=velocity.y;input.velocity[2]=velocity.z;
        input.normal[0]=normal.x;input.normal[1]=normal.y;input.normal[2]=normal.z;
        for(int s=0;s<Ns;++s){input.massFlux[s]=species[s];input.model.diffusivity[s]=p.gasDiffusivity[s];}
        auto config=surfaceWallModel(p);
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


        if((p.wallModel.family!=ugkwp::gaswall::WallFamily::LowRe))return false;
        PhysicalReal Y[Ns]{},mass=0;for(int s=0;s<Ns;++s)mass+=species[s];
        if(!interfaceComposition(species,bulk.Y,bulk.pressure,temperature,distance,p,fluxTolerance,Y)
            ||!makeInterfacePrimitive(Y,temperature,bulk.pressure,velocity,normal,normalSpeed,mass,p,result.trace,numericalFailure))return false;
        GasGradient gradient=surfaceVelocityGradient(inputGradient,bulk.velocity,result.trace.velocity,normal,distance);
        result.traction=surfaceViscousTraction(gradient,normal,surfaceMolecularViscosity(p,result.trace.temperature,result.trace.Y));
        const EnergyReal conductivity=gasMolecularConductivity(p,temperature,Y);
        const EnergyReal conductance=conductivity>0?EnergyReal(1)/(distance/conductivity+EnergyReal(p.material.gasContactResistance)):0;
        result.conductiveHeatFlux=conductance*((temperature-EnergyReal(bulk.temperature))+temperatureLow);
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
    PhysicalReal gasArea=0, solidArea=0;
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
    if(p.wallModel.family!=ugkwp::gaswall::WallFamily::LowRe&&p.wallModel.family!=ugkwp::gaswall::WallFamily::BoundaryLayer)
        return interfaceFailure(p,3862,static_cast<PhysicalReal>(p.wallModel.family),-1,ugkp::diagnostics::Code::MissingOperator);
    if(p.wallModel.family==ugkwp::gaswall::WallFamily::BoundaryLayer){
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
    const EnergyReal scale=surfaceEnergyArithmetic::auditAdd(surfaceEnergyArithmetic::auditAdd(energyArithmetic::absolute(result.gasEnergy),energyArithmetic::absolute(result.poreEnergy)),
        surfaceEnergyArithmetic::auditAdd(energyArithmetic::absolute(result.phaseEnergy),energyArithmetic::absolute(result.radiationFlux)));
    const EnergyReal suppliedRelative=EnergyReal(p.tolerances.relativeEnergy);
    const EnergyReal relative=finite(suppliedRelative)&&suppliedRelative>=0?energyArithmetic::maximum(suppliedRelative,EnergyReal(32)*std::numeric_limits<EnergyReal>::epsilon()):suppliedRelative;
    const EnergyReal relativeFluxTolerance=relative==0?EnergyReal(0):
        (scale==std::numeric_limits<EnergyReal>::infinity()?scale:surfaceEnergyArithmetic::auditProduct(relative,scale));
    return surfaceEnergyArithmetic::auditAdd(surfaceEnergyArithmetic::auditQuotientProduct(p.tolerances.absoluteEnergy,
        in.area,(in.dt>0?EnergyReal(in.dt):EnergyReal(1))),relativeFluxTolerance);
}


template<class Team,class=void> struct SurfaceProbeExecution {static constexpr int count=1,depth=1;};
template<class Team> struct SurfaceProbeExecution<Team,std::void_t<decltype(Team::probeCount)>> {static constexpr int count=Team::probeCount,depth=Team::probeDepth;};
template<class Evaluation,class=void> struct SurfaceBisectionProbeType {using type=ugkp::gpu::OrderedBisectionProbe<EnergyReal,1>;};
template<class Evaluation> struct SurfaceBisectionProbeType<Evaluation,std::void_t<typename Evaluation::BisectionProbes>> {using type=typename Evaluation::BisectionProbes;};
template<class Evaluation,class=void> struct HasSurfaceBisectionBatch:std::false_type {};
template<class Evaluation> struct HasSurfaceBisectionBatch<Evaluation,std::void_t<decltype(&Evaluation::evaluateBisection)>>:std::true_type {};
template<class Evaluation,class=void> struct HasSurfaceTemperatureOffset:std::false_type {};
template<class Evaluation> struct HasSurfaceTemperatureOffset<Evaluation,std::void_t<decltype(&Evaluation::evaluateOffset)>>:std::true_type {};
template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool bisectFeasibleSurfaceImpl(const SurfacePhysicsInput& in, const PhysicsConfig& p,
    const PhysicsConfig& trialPhysics,const MaterialPrimitive& material, EnergyReal lo, EnergyReal hi,
    SurfacePhysicsResult left, SurfacePhysicsResult right, SurfacePhysicsResult& out,SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,
    const Team& team=Team{}) {
    if ((left.thermalResidual>0)==(right.thermalResidual>0)
        && left.thermalResidual!=0 && right.thermalResidual!=0) return false;
    if (left.thermalResidual==0) { out=left; return true; }
    if (right.thermalResidual==0) { out=right; return true; }
    typename SurfaceBisectionProbeType<Evaluation>::type probes;
    for (int iteration=0; iteration<p.numerics.surface.thermalMaximumIterations; ++iteration) {
        const EnergyReal T=EnergyReal(.5)*(lo+hi);
        SurfacePhysicsResult candidate;
        if(Track){trace->attempted=T;trace->hasAttempt=true;}
        bool valid=false;
        if constexpr(HasSurfaceBisectionBatch<Evaluation>::value)
            valid=Evaluation::evaluateBisection(in,trialPhysics,material,lo,hi,probes,candidate,numericalFailure);
        else valid=Evaluation::evaluate(in,trialPhysics,material,T,false,candidate,numericalFailure);
        if(!valid)return false;
        if(Track){trace->completedState=candidate;trace->hasCompleted=true;}
        const EnergyReal fluxTolerance=surfaceThermalFluxTolerance(in,p,candidate);
        const EnergyReal requestedTemperatureTolerance=surfaceEnergyArithmetic::auditTolerance(EnergyReal(p.tolerances.absoluteTemperature),EnergyReal(p.tolerances.relativeTemperature),T);
        const EnergyReal temperatureTolerance=finite(requestedTemperatureTolerance)&&requestedTemperatureTolerance>=0?energyArithmetic::maximum(requestedTemperatureTolerance,EnergyReal(8)*std::numeric_limits<EnergyReal>::epsilon()*energyArithmetic::absolute(T)):requestedTemperatureTolerance;
        if (energyArithmetic::absolute(candidate.thermalResidual)<=fluxTolerance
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
    const MaterialPrimitive& material, EnergyReal lo, EnergyReal hi, SurfacePhysicsResult& out,SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,
    const Team& team=Team{}) {
    if (!(hi>lo)) return false;
    const EnergyReal preferred=energyArithmetic::maximum(lo,energyArithmetic::minimum(hi,material.temperature));
    bool configured=false;
    if(team.leader())configured=surfaceTemperatureConfiguration(in,p);
    if(!team.broadcast(configured))return false;
    auto trialInput=in;trialInput.wallContext.failureStatus=nullptr;
    SurfacePhysicsResult seed;
    if(Track){trace->attempted=preferred;trace->hasAttempt=true;}
    const bool seedValid=Evaluation::evaluate(trialInput,trialPhysics,material,preferred,false,seed,numericalFailure);
    if(Track&&seedValid){trace->completedState=seed;trace->hasCompleted=true;}





    const EnergyReal seedTolerance=std::numeric_limits<EnergyReal>::epsilon()*surfaceThermalFluxTolerance(in,p,seed);
    if(seedValid&&(seed.thermalResidual==0||energyArithmetic::absolute(seed.thermalResidual)<=seedTolerance)){
        out=seed;return true;
    }
    SurfacePhysicsResult last=seed;bool hasValid=seedValid;


    for (int subdivisions=p.numerics.surface.initialSubdivisions; subdivisions>0 && subdivisions<=p.numerics.surface.maximumSubdivisions;) {
        SurfacePhysicsResult previous;
        EnergyReal previousT=lo;
        bool previousValid=false;
        for (int i=0; i<=subdivisions; ++i) {
            const EnergyReal gridT=lo+(hi-lo)*static_cast<EnergyReal>(i)/subdivisions;
            const bool insert=i>0 && preferred>lo+(hi-lo)*(i-1)/subdivisions && preferred<gridT;
            for (int part=0; part<(insert ? 2 : 1); ++part) {
                const EnergyReal T=insert && part==0 ? preferred : gridT;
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
    const MaterialPrimitive& material,EnergyReal lo,EnergyReal hi,SurfacePhysicsResult& out,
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

#ifndef CHMT_MATERIALS_THERMODYNAMICS_H
#define CHMT_MATERIALS_THERMODYNAMICS_H
#include "core/Configuration.H"
#include "core/AuditArithmetic.H"
#include "materials/SolidEndpointEnergy.H"
#include <string>
#include "../../../common/gasTransport/MolecularConductivity.H"
namespace chmt {
namespace energyArithmetic {
CHMT_HD inline EnergyReal absolute(EnergyReal x){return x<0?-x:x;}
CHMT_HD inline EnergyReal maximum(EnergyReal a,EnergyReal b){return a>b?a:b;}
CHMT_HD inline EnergyReal minimum(EnergyReal a,EnergyReal b){return a<b?a:b;}
CHMT_HD inline EnergyReal add(EnergyReal a,EnergyReal b){return a+b;}
CHMT_HD inline EnergyReal difference(EnergyReal a,EnergyReal b){return a-b;}
CHMT_HD inline EnergyReal product(EnergyReal a,EnergyReal b){return a*b;}
CHMT_HD inline EnergyReal tolerance(EnergyReal a,EnergyReal r,EnergyReal scale,EnergyReal ulps=EnergyReal(32)){
    const EnergyReal floor=ulps*std::numeric_limits<EnergyReal>::epsilon();
    if(std::isfinite(r)&&r>=EnergyReal(0)&&r<floor)r=floor;
    return a+r*scale;
}
}

CHMT_HD inline PhysicalReal gasMolecularConductivity(const PhysicsConfig& p,PhysicalReal T,const PhysicalReal* Y){
    if(p.gasTransportCoefficients.prandtlSpecies<0)return EnergyReal(p.gasConductivity);
    EnergyReal mass[Ns]{};for(int j=0;j<Ns;++j)mass[j]=EnergyReal(Y[j]);
    const EnergyReal temperature=EnergyReal(T);
    const GasThermoAdapter<Ns> thermo(p.species);
    const EnergyReal cp=ugkwp::mixtureSpecificCp(mass,temperature,thermo.view());


    const auto model=molecularTransportView(p);
    const EnergyReal mu=ugkwp::molecularViscosity<Ns>(model,EnergyReal(p.gasViscosity),temperature,mass);
    return ugkwp::conductivityFromViscosityCpPr(mu,cp,
        ugkwp::molecularPrandtl<Ns>(model,EnergyReal(1),mass));
}

CHMT_HD inline PhysicalReal physicalFraction(const PhysicsConfig& p,PhysicalReal value,int component=-1) {
    if(!clipPhysicsMassFraction(p,value,3832,component)){
        using namespace ugkp::diagnostics;
        if(p.diagnostics)recordFatal(p.diagnostics,makeRecord(Code::NonFinite,3833,38,0,EntityKind::None,-1,component,value,0,0,Quantity::MassFraction));
        return undefinedValue();
    }
    return value;
}
CHMT_HD inline EnergyReal condensedE(const CondensedThermo& s,EnergyReal T) { return EnergyReal(s.e0)+EnergyReal(s.cp0)*T+EnergyReal(.5)*EnergyReal(s.cp1)*T*T; }
CHMT_HD inline bool validSpecies(const SpeciesThermo& s) {
    const GasThermoAdapter<1> thermo(&s);
    return ugkwp::validateSpeciesThermoView(thermo.view())==ugkwp::ThermoStatus::Success;
}
CHMT_HD inline bool validCondensed(const CondensedThermo& s) {
    if(!finite(s.rho)||s.rho<=0||!finite(s.cp0)||!finite(s.cp1)||!finite(s.e0)||!finite(s.Tmin)||!finite(s.Tmax)||s.Tmin<=0||s.Tmax<=s.Tmin)return false;
    return true;
}
CHMT_HD inline bool closeEnough(PhysicalReal a,PhysicalReal b,PhysicalReal absolute,PhysicalReal relative) {
    if(!finite(a)||!finite(b)||!finite(absolute)||!finite(relative)||absolute<0||relative<0)return false;
    const PhysicalReal residual=energyArithmetic::difference(a,b),tolerance=energyArithmetic::tolerance(absolute,relative,maxValue(absValue(a),absValue(b)));
    return finite(residual)&&finite(tolerance)&&absValue(residual)<=tolerance;
}
CHMT_HD inline EnergyReal caloricIntegral(EnergyReal a0,EnergyReal a1,EnergyReal a2,EnergyReal T) { return a0+T*(a1+EnergyReal(.5)*a2*T); }
struct CondensedEnergyEvaluator {
    EnergyReal a0,a1,a2;
    CHMT_HD ugkwp::ThermoStatus operator()(EnergyReal T,EnergyReal& energy,EnergyReal& capacity) const {
        energy=caloricIntegral(a0,a1,a2,T);capacity=a1+a2*T;
        if(!finite(T)||!finite(energy)||!finite(capacity))return ugkwp::ThermoStatus::NonFiniteInput;
        if(T<=0)return ugkwp::ThermoStatus::TemperatureOutOfRange;
        if(capacity<=0)return ugkwp::ThermoStatus::NonPositiveHeatCapacity;
        return ugkwp::ThermoStatus::Success;
    }
};
CHMT_HD inline bool materialInversionFailure(ugkp::diagnostics::DeviceContext* diagnostics,unsigned site,
    ugkwp::ThermoStatus status,EnergyReal target,EnergyReal T) {
    using namespace ugkp::diagnostics;
    if(diagnostics)recordFatal(diagnostics,makeRecord(status==ugkwp::ThermoStatus::NonFiniteInput?Code::NonFinite:Code::InvalidPhysicalState,
        site,38,0,EntityKind::None,-1,static_cast<int>(status),target,T,0,Quantity::InternalEnergy));
    return false;
}
template<bool Terminal=false,class OutputReal=PhysicalReal>
CHMT_HD inline bool invertCaloric(EnergyReal a0,EnergyReal a1,EnergyReal a2,EnergyReal target,EnergyReal lo,EnergyReal hi,const Tolerances& tol,OutputReal& temperature) {
    using namespace ugkp::diagnostics;
    EnergyReal result=0;
    const EnergyReal delta=target-a0;


    if(!finite(delta)||!finite(a1)||!finite(a2))
        return materialInversionFailure(tol.diagnostics,3838,ugkwp::ThermoStatus::NonFiniteInput,target,delta);
    if(delta==0&&a0!=0&&finite(lo)&&lo>0&&caloricIntegral(a0,a1,a2,lo)==target&&a1+a2*lo>0){
        result=lo;
        recordWarning(tol.diagnostics,makeRecord(Code::AccuracyResidual,3848,38,0,EntityKind::None,-1,-1,target,a0,result,Quantity::InternalEnergy));
    }else if(a2==0){
        if(a1<=0)return materialInversionFailure(tol.diagnostics,3850,ugkwp::ThermoStatus::NonPositiveHeatCapacity,target,a1);
        result=delta/a1;
    }else{


        const EnergyReal cross=std::sqrt(EnergyReal(2))*std::sqrt(energyArithmetic::absolute(a2))*std::sqrt(energyArithmetic::absolute(delta));
        EnergyReal root=0;
        if((a2<0)==(delta<0))root=std::hypot(a1,cross);
        else if(energyArithmetic::absolute(a1)>cross){
            const EnergyReal ratio=cross/energyArithmetic::absolute(a1);
            root=energyArithmetic::absolute(a1)*std::sqrt((1-ratio)*(1+ratio));
        }
        if(!finite(root)||root<=0)
            return materialInversionFailure(tol.diagnostics,3851,finite(root)?ugkwp::ThermoStatus::NonPositiveHeatCapacity:ugkwp::ThermoStatus::NonFiniteInput,target,root);
        if(a1>=0){const EnergyReal scale=energyArithmetic::maximum(a1,root);result=((delta/scale)/(a1/scale+root/scale))*2;}
        else result=root/a2-a1/a2;
    }
    EnergyReal value=0,capacity=0;
    const auto status=CondensedEnergyEvaluator{a0,a1,a2}(result,value,capacity);
    if(status!=ugkwp::ThermoStatus::Success)return materialInversionFailure(tol.diagnostics,3852,status,target,result);
    const EnergyReal residual=energyArithmetic::difference(value,target);
    const EnergyReal tolerance=energyArithmetic::tolerance(tol.absoluteEnergy,tol.relativeEnergy,energyArithmetic::maximum(energyArithmetic::absolute(target),energyArithmetic::absolute(value)));
    if(energyArithmetic::absolute(residual)>tolerance)recordWarning(tol.diagnostics,makeRecord(Code::AccuracyResidual,3854,38,0,EntityKind::None,-1,-1,residual,tolerance,result,Quantity::InternalEnergy));
    if(result<lo||result>hi)
        recordWarning(tol.diagnostics,makeRecord(Code::AccuracyResidual,3820,38,0,EntityKind::None,-1,-1,result,result<lo?lo:hi,0,Quantity::Temperature));
    temperature=result;return true;
}
CHMT_HD inline ugkwp::ThermoInversionControls<EnergyReal> gasThermoControls(const Tolerances& tol) {
    ugkwp::ThermoInversionControls<EnergyReal> controls;
    controls.absoluteEnergyTolerance=tol.absoluteEnergy;controls.relativeEnergyTolerance=tol.relativeEnergy;
    controls.absoluteTemperatureTolerance=tol.absoluteTemperature;controls.relativeTemperatureTolerance=tol.relativeTemperature;
    return ugkwp::castThermoControls<EnergyReal>(controls);
}
CHMT_HD inline EnergyReal materialInversionEnergyTolerance(const Tolerances& tol,EnergyReal target) {
    return energyArithmetic::tolerance(tol.absoluteEnergy,tol.relativeEnergy,energyArithmetic::absolute(target));
}
CHMT_HD inline EnergyReal materialInversionTemperatureTolerance(const Tolerances& tol,EnergyReal candidate) {
    return energyArithmetic::tolerance(tol.absoluteTemperature,tol.relativeTemperature,energyArithmetic::absolute(candidate),EnergyReal(8));
}
#include "materials/MaterialTemperatureInversion.inc"
CHMT_HD inline bool recoverGas(const GasQ& q,Real volume,const PhysicsConfig& p,GasPrimitive& out,DeviceStatus* status,int index) {
    const auto physicalFailure=[&](PhysicalReal value,int component,unsigned quantity) {
        using namespace ugkp::diagnostics;
        recordFatal(p.diagnostics,makeRecord(finite(value)?Code::InvalidPhysicalState:Code::NonFinite,
            3858,38,0,EntityKind::Cell,index,component,value,0,0,quantity));
        return failStatus(status,finite(value)?ErrorCode::InvalidInput:ErrorCode::Nonfinite,index,value,ErrorLocation::Cell);
    };
    if(!finite(volume)||volume<=0)return physicalFailure(volume,-1,ugkp::diagnostics::Quantity::Unspecified);
    if(!finite(q.mass)||q.mass<=0)return physicalFailure(q.mass,-1,ugkp::diagnostics::Quantity::Unspecified);

    if(volume<1&&q.mass>std::numeric_limits<PhysicalReal>::max()*PhysicalReal(volume))
        return physicalFailure(std::numeric_limits<PhysicalReal>::infinity(),-1,ugkp::diagnostics::Quantity::Density);
    const PhysicalReal momentum[]={q.momentum.x,q.momentum.y,q.momentum.z};
    for(int d=0;d<3;++d)if(!finite(momentum[d]))return physicalFailure(momentum[d],d,ugkp::diagnostics::Quantity::Unspecified);
    if(!finite(q.energy))return physicalFailure(q.energy,-1,ugkp::diagnostics::Quantity::InternalEnergy);
    PhysicalReal sum=0; EnergyReal R=0,lo=0,hi=std::numeric_limits<EnergyReal>::max();
    PhysicalReal masses[Ns]{};
    for(int s=0;s<Ns;++s){
        PhysicalReal Y=q.species[s]/q.mass;
        if(!finite(Y))return physicalFailure(Y,s,ugkp::diagnostics::Quantity::MassFraction);
        if(!clipPhysicsMassFraction(p,Y,3810,s))return physicalFailure(Y,s,ugkp::diagnostics::Quantity::MassFraction);
        const PhysicalReal m=q.mass*Y;masses[s]=m;
        sum=energyArithmetic::add(sum,m);if(m==0)continue;
        if(!validSpecies(p.species[s]))return failStatus(status,ErrorCode::PropertyRange,index,s,ErrorLocation::Cell);
        const auto& t=p.species[s];R+=EnergyReal(m)*EnergyReal(t.R);
        lo=energyArithmetic::maximum(lo,EnergyReal(t.Tmin));hi=energyArithmetic::minimum(hi,EnergyReal(t.Tmax));
    }
    if(!closeEnough(sum,q.mass,p.tolerances.absoluteMass,p.tolerances.relativeMass))
        reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3811,energyArithmetic::difference(sum,q.mass),0);
    const EnergyReal mass=EnergyReal(q.mass),ux=EnergyReal(q.momentum.x)/mass,uy=EnergyReal(q.momentum.y)/mass,uz=EnergyReal(q.momentum.z)/mass;
    const PhysicalVec3 velocity={ux,uy,uz};const EnergyReal kinetic=EnergyReal(.5)*mass*(ux*ux+uy*uy+uz*uz);
    const GasThermoAdapter<Ns> thermo(p.species);
    const MaterialEnergyEvaluator energy{thermo.view(p.diagnostics),masses,0,0,0,p.species};
    EnergyReal T=0;if(!invertMaterialEnergy(energy,q.energy-kinetic,lo,hi,p.tolerances,T,p.diagnostics,p.numerics.thermoMaximumIterations))
        return failStatus(status,ErrorCode::PropertyRange,index,q.energy-kinetic,ErrorLocation::Cell);
    GasPrimitive candidate{};candidate.rho=q.mass/PhysicalReal(volume);candidate.velocity=velocity;candidate.temperature=T;
    EnergyReal internal=0,capacity=0;if(energy(EnergyReal(T),internal,capacity)!=ugkwp::ThermoStatus::Success)return failStatus(status,ErrorCode::PropertyRange,index,T,ErrorLocation::Cell);
    const EnergyReal Rmix=R/mass,cv=capacity/mass;
    candidate.pressure=EnergyReal(candidate.rho)*Rmix*EnergyReal(T);candidate.soundSpeed=std::sqrt((EnergyReal(1)+Rmix/cv)*Rmix*EnergyReal(T));
    for(int s=0;s<Ns;++s)candidate.Y[s]=masses[s]/q.mass;
    if(!finite(candidate.rho))return physicalFailure(candidate.rho,-1,ugkp::diagnostics::Quantity::Density);
    if(!finite(candidate.pressure))return physicalFailure(candidate.pressure,-1,ugkp::diagnostics::Quantity::Pressure);
    if(!finite(candidate.soundSpeed))return physicalFailure(candidate.soundSpeed,-1,ugkp::diagnostics::Quantity::Velocity);
    out=candidate;return true;
}
CHMT_HD inline bool recoverGas(const GasQ& q,Real volume,const PhysicsConfig& p,GasPrimitive& out) { return recoverGas(q,volume,p,out,nullptr,-1); }


CHMT_HD inline GasQ invalidGas() {
    GasQ q{};q.mass=q.energy=undefinedValue();q.momentum={undefinedValue(),undefinedValue(),undefinedValue()};
    for(int s=0;s<Ns;++s)q.species[s]=undefinedValue();
    return q;
}
CHMT_HD inline GasQ conservativeGas(const GasPrimitive& w,Real volume,const PhysicsConfig& p) {
    if(!finite(volume)||volume<=0||!finite(w.rho)||w.rho<=0||!finite(w.velocity)||!finite(w.temperature)||w.temperature<=0)return invalidGas();
    PhysicalReal sum=0;GasQ q{};q.mass=w.rho*PhysicalReal(volume);q.momentum=q.mass*w.velocity;
    const EnergyReal ux=EnergyReal(w.velocity.x),uy=EnergyReal(w.velocity.y),uz=EnergyReal(w.velocity.z);
    q.energy=EnergyReal(.5)*EnergyReal(q.mass)*(ux*ux+uy*uy+uz*uz);
    for(int s=0;s<Ns;++s){
        PhysicalReal fraction=w.Y[s];if(!clipPhysicsMassFraction(p,fraction,3813,s))return invalidGas();
        sum+=fraction;
        q.species[s]=q.mass*fraction;if(fraction==0)continue;
        if(!validSpecies(p.species[s]))return invalidGas();
        q.energy+=EnergyReal(q.species[s])*speciesE(p.species[s],EnergyReal(w.temperature));
    }
    if(!finite(q.mass)||!finite(q.energy))return invalidGas();
    if(!closeEnough(sum,1,p.tolerances.relativeMass,p.tolerances.relativeMass))
        reportPhysicsWarning(p,ugkp::diagnostics::Code::ConservationResidual,3814,sum-1,0);
    return q;
}




#include "materials/RecoverSolidTemperature.inc"

template<bool Terminal=false>
CHMT_HD inline PhysicalReal reactionRate(const Reaction& r,const PhysicalReal* condensedMass,PhysicalReal volume,PhysicalReal T) {
    if((!finite(volume)||volume<=0||!finite(T)||T<=0||!finite(r.A)||r.A<=0||!finite(r.temperaturePower)||!finite(r.activationEnergy)||r.activationEnergy<0))return undefinedValue();
    PhysicalReal rate=r.A*volume*std::pow(T,r.temperaturePower)*std::exp(-r.activationEnergy/(universalGasConstant*T));
    for(int c=0;c<Nc;++c){
        if((!finite(condensedMass[c])||condensedMass[c]<0||!finite(r.order[c])||r.order[c]<0))return undefinedValue();
        if(r.order[c]>0)rate*=std::pow(condensedMass[c]/volume,r.order[c]);
    }
    return finite(rate)&&rate>=0?rate:undefinedValue();
}
CHMT_HD inline EnergyReal reactionFormationEnergy(const Reaction& r,const PhysicsConfig& p) {
    EnergyReal value=0;for(int c=0;c<Nc;++c)value+=EnergyReal(r.condensedNu[c])*EnergyReal(p.condensed[c].e0);
    for(int s=0;s<Ns;++s)if(r.gasNu[s]!=0){


        if(p.species[s].model!=ugkwp::SpeciesThermoModel::LinearCp)return undefinedValue();
        value+=EnergyReal(r.gasNu[s])*EnergyReal(p.species[s].e0);
    }
    return value;
}



CHMT_HD inline bool limitReactionExtent(const Reaction& r,const SolidQ& q,PhysicalReal requested,PhysicalReal& accepted,DeviceStatus* status=nullptr,int index=-1) {
    if(!finite(requested)||requested<0)return failStatus(status,ErrorCode::InvalidInput,index,requested,ErrorLocation::Cell);
    PhysicalReal extent=requested;
    for(int c=0;c<Nc;++c){
        if(!finite(q.condensed[c])||q.condensed[c]<0||!finite(r.condensedNu[c]))return failStatus(status,ErrorCode::Inventory,index,q.condensed[c],ErrorLocation::Cell);
        if(r.condensedNu[c]<0)extent=minValue(extent,q.condensed[c]/(-r.condensedNu[c]));
    }
    for(int s=0;s<Ns;++s){
        if(!finite(q.pore[s])||q.pore[s]<0||!finite(r.gasNu[s]))return failStatus(status,ErrorCode::Inventory,index,q.pore[s],ErrorLocation::Cell);
        if(r.gasNu[s]<0)extent=minValue(extent,q.pore[s]/(-r.gasNu[s]));
    }
    if(!finite(extent))return failStatus(status,ErrorCode::Nonfinite,index,extent,ErrorLocation::Cell);
    accepted=extent;return true;
}
CHMT_HD inline bool applyReactionExtent(const Reaction& r,int reactionIndex,PhysicalReal extent,SolidQ& q,DeviceStatus* status=nullptr,int index=-1) {
    if(reactionIndex<0||reactionIndex>=Nr||!finite(q.energy)||!finite(q.porosity))
        return failStatus(status,ErrorCode::InvalidInput,index,reactionIndex,ErrorLocation::Cell);
    PhysicalReal bound=0;if(!limitReactionExtent(r,q,extent,bound,status,index))return false;
    if(extent>bound)return failStatus(status,ErrorCode::Inventory,index,extent,ErrorLocation::Cell);
    SolidQ candidate=q;
    for(int c=0;c<Nc;++c){candidate.condensed[c]+=extent*r.condensedNu[c];if(!finite(candidate.condensed[c])||candidate.condensed[c]<0)return failStatus(status,ErrorCode::Inventory,index,candidate.condensed[c],ErrorLocation::Cell);}
    for(int s=0;s<Ns;++s){candidate.pore[s]+=extent*r.gasNu[s];if(!finite(candidate.pore[s])||candidate.pore[s]<0)return failStatus(status,ErrorCode::Inventory,index,candidate.pore[s],ErrorLocation::Cell);}
    candidate.progress[reactionIndex]+=extent;
    if(!finite(candidate.progress[reactionIndex])||candidate.progress[reactionIndex]<0)return failStatus(status,ErrorCode::Inventory,index,candidate.progress[reactionIndex],ErrorLocation::Cell);
    q=candidate;return true;
}
}
#endif

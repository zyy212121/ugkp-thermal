#ifndef CHMT_CONFIGURATION_INPUTVALIDATION_H
#define CHMT_CONFIGURATION_INPUTVALIDATION_H
#include "core/HostState.H"
#include "core/ThermalBoundary.H"
#include "materials/Thermodynamics.H"
#include <cmath>
#include <limits>
#include <sstream>
#include <iomanip>
#include <string>
#include <type_traits>
namespace chmt {
namespace inputValidation {
template<class T> inline bool finiteValue(T x){ return std::isfinite(double(x)); }
template<class V> inline bool finiteVector(const V& v){ return finiteValue(v.x)&&finiteValue(v.y)&&finiteValue(v.z); }
template<class T> inline bool nonnegative(T x){ return finiteValue(x)&&double(x)>=0; }
template<class T> inline bool positive(T x){ return finiteValue(x)&&double(x)>0; }
}
inline bool validateReaction(const Reaction& r,const PhysicsConfig& p,const std::string& label,std::string& error) {
    using namespace inputValidation;
    using Coefficient=std::decay_t<decltype(r.condensedNu[0])>;
    const std::string prefix=label+": ";
    if(!positive(r.A)||!finiteValue(r.temperaturePower)||!nonnegative(r.activationEnergy)){error=prefix+"Arrhenius parameters require A>0, finite temperaturePower and activationEnergy>=0";return false;}
    if(p.nElements<=0||p.nElements>Ne){error=prefix+"elements must list at least one element";return false;}
    double sum=0,scale=0,element[Ne]{},elementScale[Ne]{};bool consumes=false,produces=false;
    const auto addCoefficient=[&](double nu,const auto* composition)->bool {
        if(!std::isfinite(nu))return false;
        sum+=nu;scale+=std::fabs(nu);consumes=consumes||nu<0;produces=produces||nu>0;
        double defined=0;
        for(int e=0;e<Ne;++e){
            const double n=double(composition[e]);
            if(!std::isfinite(n)||n<0)return false;
            if(e<p.nElements)defined+=n;
            element[e]+=nu*n;elementScale[e]+=std::fabs(nu*n);
        }
        return nu==0||defined>0;
    };
    for(int c=0;c<Nc;++c){
        if(!nonnegative(r.order[c])||(double(r.order[c])>0&&double(r.condensedNu[c])>=0)){error=prefix+"condensed order must be nonnegative and only on consumed constituents";return false;}
        if(!addCoefficient(double(r.condensedNu[c]),p.condensed[c].element)){error=prefix+"condensed coefficient or element composition is invalid";return false;}
    }
    for(int s=0;s<Ns;++s)if(!addCoefficient(double(r.gasNu[s]),p.species[s].element)){error=prefix+"gas coefficient or element composition is invalid";return false;}
    if(!consumes||!produces||!(scale>0)||!std::isfinite(scale)){error=prefix+"stoichiometry must consume and produce mass";return false;}
    const auto imbalance=[&](const std::string& quantity,double value,double limit) {
        std::ostringstream message;
        message<<prefix<<quantity<<" imbalance "<<std::scientific
               <<std::setprecision(std::numeric_limits<double>::max_digits10-1)
               <<value<<" exceeds "<<limit;
        error=message.str();
        return false;
    };
    const double epsilon=64*double(std::numeric_limits<Coefficient>::epsilon());
    const double massTolerance=epsilon+double(p.tolerances.relativeMass);
    if(std::fabs(sum)/scale>massTolerance)return imbalance("stoichiometric mass",sum/scale,massTolerance);
    for(int e=0;e<Ne;++e){
        const double threshold=epsilon*std::fmax(1,elementScale[e]);
        if(!std::isfinite(element[e])||std::fabs(element[e])>threshold)
            return imbalance("element "+std::to_string(e),element[e],threshold);
    }
    error.clear();return true;
}
inline bool validatePhysicsConfig(const PhysicsConfig& p,std::string& error) {
    using namespace inputValidation;
    for(int s=0;s<Ns;++s)if(!validSpecies(p.species[s])){error="gas species "+std::to_string(s)+": invalid thermo table";return false;}
    for(int c=0;c<Nc;++c)if(!validCondensed(p.condensed[c])||!nonnegative(p.condensed[c].conductivity)){error="condensedThermo constituent "+std::to_string(c)+": requires rho>0, finite cp/e0, conductivity>=0 and 0<Tmin<Tmax";return false;}
    if(p.nReactions<0||p.nReactions>Nr||p.nElements<0||p.nElements>Ne){error="reaction or element count exceeds compiled capacity";return false;}
    if(p.enableReactions&&p.nReactions==0){error="enableReactions requires at least one entry in reactions";return false;}
    for(int r=0;r<p.nReactions;++r)if(!validateReaction(p.reactions[r],p,"reactions "+std::to_string(r),error))return false;
    if(!nonnegative(p.permeability)||!nonnegative(p.poreViscosity)||(double(p.permeability)>0&&!(double(p.poreViscosity)>0))){error="permeability and poreViscosity must be nonnegative, with poreViscosity>0 when permeability>0";return false;}
    if(!nonnegative(p.gasViscosity)||!nonnegative(p.gasConductivity)||!finiteVector(p.gravity)){error="gas transport coefficients must be nonnegative and gravity finite";return false;}
    for(int s=0;s<Ns;++s)if(!nonnegative(p.gasDiffusivity[s])||!nonnegative(p.poreEffectiveDiffusivity[s])){error="gas species "+std::to_string(s)+": diffusivity must be nonnegative";return false;}
    const auto& t=p.tolerances;
    const double absolute[]={double(t.absoluteMass),double(t.absoluteEnergy),double(t.absoluteTemperature),double(t.absoluteGeometry)};
    const double relative[]={double(t.relativeMass),double(t.relativeEnergy),double(t.relativeTemperature),double(t.relativeGeometry)};
    const char* names[]={"Mass","Energy","Temperature","Geometry"};
    for(int i=0;i<4;++i)if(!nonnegative(absolute[i])||!nonnegative(relative[i])||absolute[i]+relative[i]==0){error=std::string("chmt.tolerances absolute/relative")+names[i]+" must be finite, nonnegative and not both zero";return false;}
    if(!positive(p.maxDt)||!positive(p.cfl)||!nonnegative(p.minDt)||double(p.maxDt)<double(p.minDt)){error="gasTimeStep requires maxDeltaT>0, maxCo>0 and 0<=minDeltaT<=maxDeltaT";return false;}
    if(p.spatialOrder!=1&&p.spatialOrder!=2){error="chmt.material.reconstruction spatialOrder must be 1 or 2";return false;}
    if(p.enableSst){
        const auto& s=p.sst;
        const double constants[]={double(s.a1),double(s.b1),double(s.betaStar),double(s.beta1),double(s.beta2),double(s.gamma1),double(s.gamma2),double(s.sigmaK1),double(s.sigmaK2),
            double(s.sigmaOmega1),double(s.sigmaOmega2),double(s.turbulentPrandtl),double(s.turbulentSchmidt),double(s.productionLimit)};
        for(double value:constants)if(!positive(value)){error="SST model constants must be positive";return false;}
        if(!nonnegative(s.minimumK)||!nonnegative(s.minimumOmega)){error="SST minimumK and minimumOmega must be nonnegative";return false;}
    }
    const auto& m=p.meshMotion;
    if(hasThermalExpansion(m.policy)){
        if(!finiteValue(m.volumetricExpansionCoefficient)||!positive(m.referenceTemperature)){error="meshMotion thermal expansion requires a finite coefficient and referenceTemperature>0";return false;}
        if(m.policy==MeshMotionPolicy::ThermalExpansion&&p.material.enableSurfaceReactions){error="surface reactions with expansion require CoupledRecessionThermalExpansion";return false;}
    }
    if(!finiteVector(m.amplitude)||!finiteVector(m.spatialWaveNumber)||!finiteVector(m.spatialOrigin)||!finiteValue(m.angularFrequency)||!finiteValue(m.timeOrigin)){error="meshMotion parameters must be finite";return false;}
    if(!p.enableGas&&(p.enableSst||p.enableParticles)){error="SST and particles require enableGas";return false;}
    error.clear();return true;
}
inline bool validateMaterialPolicy(const PhysicsConfig& p,std::string& error) {
    using namespace inputValidation;
    const auto& m=p.material;
    if(!nonnegative(m.gasContactResistance)||!nonnegative(m.solidContactResistance)){error="material contact resistances must be finite nonnegative m^2 K/W";return false;}
    if(!nonnegative(m.minimumPorosity)||!finiteValue(m.maximumPorosity)||double(m.maximumPorosity)>1||double(m.minimumPorosity)>double(m.maximumPorosity)){error="material porosity bounds require 0<=minimumPorosity<=maximumPorosity<=1";return false;}
    if(m.nSurfaceReactions<0||m.nSurfaceReactions>Nr||(m.enableSurfaceReactions&&m.nSurfaceReactions==0)){error="enableSurfaceReactions requires at least one entry in material.surfaceReactions";return false;}
    for(int r=0;r<m.nSurfaceReactions;++r){
        const std::string label="material.surfaceReactions "+std::to_string(r);
        if(!validateReaction(m.surfaceReactions[r],p,label,error))return false;
        for(int s=0;s<Ns;++s){
            const auto order=m.surfaceGasOrder[r][s];
            if(!nonnegative(order)||(double(order)>0&&double(m.surfaceReactions[r].gasNu[s])>=0)){error=label+": gasOrder must be nonnegative and only on consumed gas species";return false;}
        }
    }
    error.clear();return true;
}
inline bool validateCoupledInput(const ModelConfig& model,const HostState& state,std::string& error) {
    const auto& p=model.physics;
    if(!validateSpeciesSet(model,error))return false;
    if(!validatePhysicsConfig(p,error))return false;
    if(!validateMaterialPolicy(p,error))return false;
    if(!validateWallModelConfig(p,error))return false;
    if(!validateThermalBoundaries(state.gasMesh,error)){error="gas mesh: "+error;return false;}
    if(!validateThermalBoundaries(state.solidMesh,error)){error="solid mesh: "+error;return false;}
    error.clear();return true;
}
}
#endif

#pragma once
#include "MixtureThermo.H"
#include "GasStateView.H"

namespace ugkwp
{


// The explicit time-step diagonal and the physical face operator must
// select the same faces, including prescribed compositions at inlets.
template<class State>
UGKWP_GAS_HD inline bool speciesDiffusionActive(const State& s,int f,int neighbour,
    int boundaryKind,bool includeTurbulence)
{
    if constexpr(GasStateTraits<State>::speciesCount<2)return false;
    else return mixtureGasActive(s) && (s.gasSpecies.diffusivity || gasVariableDiffusivity(s)
        || (includeTurbulence && s.turbulenceModel!=0))
        && (neighbour>=0 || (boundaryKind==0 && s.gasSpecies.compositionBoundaryFixed[f]!=0));
}

template<class State,class Primitive,class R>
UGKWP_GAS_HD inline void gasFaceSpeciesTransportProperties(const State& s,int f,int own,int nei,
    const Primitive& left,const Primitive& right,bool includeTurbulence,
    R* diffusion,R& density,R& eddyViscosity,R& temperature)
{
    const R w=s.faceWeight[f]<R(0)?R(0):(s.faceWeight[f]>R(1)?R(1):s.faceWeight[f]);
    temperature=nei>=0?w*left.T+(R(1)-w)*right.T:right.T;
    const R pressure=nei>=0?w*left.p+(R(1)-w)*right.p:right.p;
    density=nei>=0?w*left.rho+(R(1)-w)*right.rho:right.rho;
    eddyViscosity=includeTurbulence&&s.turbulenceModel!=0
        ?(nei>=0?w*s.nut[own]+(R(1)-w)*s.nut[nei]:s.nut[own]):R(0);
    for(int k=0;k<GasStateTraits<State>::speciesCount;++k)
        diffusion[k]=gasLocalMolecularDiffusivity(s,k,temperature,pressure);
}

template<bool WithEnthalpy=true,class Real, int Ns, class TableReal>
UGKWP_GAS_HD inline bool correctedSpeciesDiffusion
(
    const Real (&massFraction)[Ns], const Real (&gradNormalArea)[Ns],
    Real density, const Real* molecularD, Real eddyViscosity, Real schmidt,
    Real temperature, const SpeciesThermoView<TableReal,Ns>& thermo,
    Real (&flux)[Ns], Real& enthalpyFlux, const bool trialEligibility=false, bool* evaluated=nullptr
)
{
    using namespace ugkp::diagnostics;
    (void)trialEligibility;
    if(evaluated)*evaluated=false;
    if(!gasFinite(density)||!gasFinite(eddyViscosity)||!gasFinite(schmidt)||schmidt==Real(0)) {
        gasThermoDetail::failure(thermo.diagnostics,ThermoStatus::NonFiniteInput,(!gasFinite(density)||!gasFinite(eddyViscosity)||!gasFinite(schmidt))?Code::NonFinite:Code::ZeroDenominator,-1,!gasFinite(density)?density:(!gasFinite(eddyViscosity)?eddyViscosity:schmidt),!gasFinite(density)?Quantity::Density:(!gasFinite(eddyViscosity)?Quantity::Unspecified:Quantity::Denominator));
        return false;
    }
    const Real turbulentD=eddyViscosity/schmidt;
    Real raw[Ns],sumRaw=0,sumY=0;
    for(int k=0;k<Ns;++k) {
        const Real D=molecularD?molecularD[k]:Real(0);
        if(!gasFinite(D)||!gasFinite(massFraction[k])||!gasFinite(gradNormalArea[k])) {
            gasThermoDetail::failure(thermo.diagnostics,ThermoStatus::NonFiniteInput,Code::NonFinite,k,!gasFinite(massFraction[k])?massFraction[k]:(!gasFinite(D)?D:gradNormalArea[k]));
            return false;
        }
        if(massFraction[k]<Real(0)||D<Real(0)||turbulentD<Real(0)||density<=Real(0)){
            if(thermo.diagnostics)recordFatal(thermo.diagnostics,makeRecord(Code::InvalidPhysicalState,2305,0,0,
                EntityKind::Species,k,k,massFraction[k]<Real(0)?massFraction[k]:(D<Real(0)?D:(density<=0?density:turbulentD))));
            return false;
        }
        sumY+=massFraction[k];
        raw[k]=-density*(D+turbulentD)*gradNormalArea[k];
        sumRaw+=raw[k];
    }
    const Real tolerance=Real(64*Ns)*std::numeric_limits<Real>::epsilon();
    if(!gasFinite(sumY)||std::fabs(sumY-Real(1))>tolerance){
        if(thermo.diagnostics)recordFatal(thermo.diagnostics,makeRecord(Code::InvalidPhysicalState,10005,0,0,
            EntityKind::None,-1,-1,sumY,1,sumY,Quantity::Conservation));
        return false;
    }
    // Mixture-averaged correction velocity. Compute the dependent diffusive
    // flux by closure. Subtracting a common h avoids a large cancelling sum.
    projectDiffusiveFlux(massFraction,raw,sumRaw,flux);
    // ODE walls add the same species flux with their interval enthalpies.
    // They need no second set of evaluations at a single face temperature.
    if constexpr(!WithEnthalpy){
        for(int k=0;k<Ns;++k)if(!gasFinite(flux[k])){
            gasThermoDetail::failure(thermo.diagnostics,ThermoStatus::NonFiniteInput,Code::NonFinite,k,flux[k]);
            return false;
        }
        enthalpyFlux=0;
        if(evaluated)*evaluated=true;
        return true;
    }
    Real energy=0,reference=0;
    for(int k=0;k<Ns;++k) {
        gasThermoDetail::SpeciesValues<Real> values;
        const auto status=gasThermoDetail::evaluateSpecies<Real,Ns,TableReal,false,true>(k,temperature,thermo,values);
        if(status!=ThermoStatus::Success)return false;
        if(!gasFinite(flux[k])){gasThermoDetail::failure(thermo.diagnostics,ThermoStatus::NonFiniteInput,Code::NonFinite,k,flux[k]);return false;}
        if(k==0)reference=values.h;
        else energy=std::fma(values.h-reference,flux[k],energy);
    }
    if(!gasFinite(energy)){gasThermoDetail::failure(thermo.diagnostics,ThermoStatus::NonFiniteInput,Code::NonFinite,-1,energy);return false;}
    enthalpyFlux=energy;if(evaluated)*evaluated=true;return true;
}
}

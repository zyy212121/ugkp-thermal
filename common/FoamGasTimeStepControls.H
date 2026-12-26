#pragma once
#include "FoamSolverScheme.H"
#include "Switch.H"
#include "gasNumerics/TransportStability.H"
#include "GpuSchedulingConfiguration.H"
namespace ugkp { namespace solverControls {
struct GasTimeStepControls {
    ugkwp::transport::Policy transport;
    bool adjustTimeStep=false;
    Foam::scalar maxCo=.5,maxDeltaT=Foam::GREAT;
    Foam::label courantUpdateInterval=Foam::GpuSchedulingConfiguration{}.courantUpdateInterval;
    Foam::scalar maximumTimeStepGrowth=Foam::GpuSchedulingConfiguration{}.maxDeltaTGrowth;
};
inline void resolveGasTransport(const Foam::Time& time, const Foam::word& region,
    GasTimeStepControls& controls, bool sst, ugkwp::gaswall::WallFamily wall, bool equilibriumOde=false)
{
    const ugkwp::transport::Regime regime{sst,wall,
        controls.adjustTimeStep,int(controls.courantUpdateInterval),equilibriumOde};
    const auto& scheme=startupScheme(time);
    Foam::scalar diffusion=regime.defaultDiffusionNumber();
    Foam::label donor=regime.donorSupported() ? 1 : 0;
    const bool explicitNumber=scheme.read("gasTimeStep","maxDiffusionNumber",diffusion,"transportPolicy",region);
    scheme.read("gasTimeStep","limitSstOutflow",donor,"transportPolicy",region);
    if (const char* error=regime.resolve(controls.maxCo,diffusion,donor,controls.transport))
        FatalErrorInFunction << error << Foam::exit(Foam::FatalError);
    const bool eligible=regime.correctionSupported();
    Foam::word integration(eligible&&!explicitNumber?"semiImplicit":"explicit");
    scheme.read("gasTimeStep","diffusionIntegration",integration,"transportPolicy",region);
    if(integration!="explicit" && integration!="semiImplicit")
        FatalErrorInFunction<<"unknown gasTimeStep.diffusionIntegration "<<integration<<Foam::exit(Foam::FatalError);
    controls.transport.parabolicCorrection=integration=="semiImplicit";
    if(controls.transport.parabolicCorrection && (explicitNumber || !eligible))
        FatalErrorInFunction<<"semiImplicit needs lowRe, wallFunction or equilibriumOde SST and a fixed clock or adaptive stepping with per-step Courant, "
            <<"without an explicit maxDiffusionNumber"<<Foam::exit(Foam::FatalError);
    if (ugkp::precision::compiledBits==32 && diffusion>0
        && (!(float(controls.transport.diffusionWeight)>0)
            || !std::isfinite(float(controls.transport.diffusionWeight))))
        FatalErrorInFunction << "diffusion weight outside FP32 range" << Foam::exit(Foam::FatalError);
}

inline bool readAdaptiveSwitch(const Foam::dictionary& control, bool defaultValue)
{
    return control.lookupOrDefault<Foam::Switch>("adjustTimeStep",defaultValue);
}
inline GasTimeStepControls readGasTimeStepControls(const Foam::Time& time,
    const Foam::word& region=Foam::word::null, GasTimeStepControls c={}) {
    const auto& scheme=startupScheme(time);
#define UGKP_GAS_TIME(Key) scheme.read("gasTimeStep",#Key,c.Key,"effectiveDefault",region)
    c.adjustTimeStep=readAdaptiveSwitch(time.controlDict(),c.adjustTimeStep);
    Foam::Info << "TIME_CONTROL adjustTimeStep=" << c.adjustTimeStep
        << " source=system/controlDict readOnce=1" << Foam::endl;
    UGKP_GAS_TIME(maxCo);UGKP_GAS_TIME(maxDeltaT);
    UGKP_GAS_TIME(courantUpdateInterval);UGKP_GAS_TIME(maximumTimeStepGrowth);
#undef UGKP_GAS_TIME
    return c;
}
inline GasTimeStepControls physicalGasTimeControls(const Foam::Time& time,
    const Foam::word& region,bool sst,int wallTreatment,bool equilibriumOde=false)
{
    GasTimeStepControls c;
    const auto wall=ugkwp::gaswall::WallFamily(wallTreatment);
    const ugkwp::transport::Regime defaults{sst,wall,readAdaptiveSwitch(time.controlDict(),false),1,equilibriumOde};
    if (defaults.defaultDiffusionNumber()>0) c.courantUpdateInterval=1;
    c=readGasTimeStepControls(time,region,c);
    resolveGasTransport(time,region,c,sst,wall,equilibriumOde);
    return c;
}
}}

#pragma once
#include "FoamSolverScheme.H"
#include "scalar.H"
#include <type_traits>
namespace ugkp { namespace solverControls {
using SteadySolverReal=typename std::conditional<ugkp::precision::compiledBits==32,float,Foam::scalar>::type;
struct GasSteadyControls {
    SteadySolverReal maxCo=SteadySolverReal(.5);
    Foam::scalar maxDeltaT=Foam::GREAT,boundaryTime=0,referenceTime=1;
    SteadySolverReal relativeTolerance=sizeof(SteadySolverReal)==4?SteadySolverReal(1e-4):SteadySolverReal(1e-8);
    SteadySolverReal absoluteTolerance=0;
    Foam::label residualInterval=10,minimumIterations=1;
};

inline void readSteadyCount(const Scheme& scheme,const char* module,const char* key,
    Foam::label& value,Foam::label minimum,const Foam::word& region) {
    const auto section=scheme.section(module,region);
    const bool supplied=section.readIfPresent(key,value,false,false);
    const Foam::label requested=value;
    value=Foam::max(minimum,value);
    Foam::Info<<"SCHEME_COUNT module="<<module<<" key="<<key<<" requested="<<requested
        <<" effective="<<value<<" existingMinimum="<<minimum<<Foam::nl;
    scheme.report(module,key,value,supplied,"effectiveDefault",region);
}
inline GasSteadyControls readGasSteadyControls(const Foam::Time& time,
    Foam::scalar restartBoundaryTime,const Foam::word& region=Foam::word::null) {
    GasSteadyControls c;c.boundaryTime=restartBoundaryTime;
    const auto& scheme=startupScheme(time);
#define UGKP_STEADY_GAS(Key) scheme.read("steadyGas",#Key,c.Key,"precisionDefault/restartClock",region)
    UGKP_STEADY_GAS(maxCo);UGKP_STEADY_GAS(maxDeltaT);UGKP_STEADY_GAS(boundaryTime);
    UGKP_STEADY_GAS(relativeTolerance);UGKP_STEADY_GAS(absoluteTolerance);
    UGKP_STEADY_GAS(minimumIterations);UGKP_STEADY_GAS(referenceTime);
#undef UGKP_STEADY_GAS
    readSteadyCount(scheme,"steadyGas","residualInterval",c.residualInterval,1,region);
    return c;
}
}}

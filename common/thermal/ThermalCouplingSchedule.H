#pragma once
#include "dictionary.H"
#include "scalar.H"
#include "label.H"
#include "../FoamSolverScheme.H"
#include "../DiagnosticsHost.H"
#include "../gpu/PhysicalEventClock.H"
namespace ugkp { namespace thermal {
inline gpu::OutputCouplingClock readOutputCouplingClock
(
    const Foam::Time& time,bool radiationEnabled,double zeroContactPeriod=0
)
{
    const auto& scheme=ugkp::solverControls::startupScheme(time);
    Foam::scalar contact=1,radiation=1;
    scheme.read("thermalCoupling","solidContactCouplingInterval",contact);
    scheme.read("thermalCoupling","radiationCouplingFrequency",radiation);
    const auto& controls=time.controlDict();
    const auto mode=controls.lookupOrDefault<Foam::word>("writeControl","timeStep");
    const auto write=controls.lookupOrDefault<Foam::scalar>("writeInterval",1);
    const double outputPeriod=(mode=="runTime"||mode=="adjustableRunTime") && write>0
        ?time.userTimeToTime(write):0;
    auto clock=gpu::makeOutputCouplingClock(outputPeriod,contact,radiation,radiationEnabled);
    if(clock.contactPeriod==0 && zeroContactPeriod>0){
        clock.contactPeriod=zeroContactPeriod;
        clock.radiationPeriod=radiationEnabled?zeroContactPeriod*gpu::couplingFraction(radiation):0;
    }

    const bool timed=clock.outputPeriod>0;
    const bool hasRadiation=clock.radiationPeriod>0;
    const bool followRadiation=hasRadiation &&
        gpu::reachedEventTime(clock.contactPeriod,clock.radiationPeriod);
    const char* contactBasis=timed?"writeInterval":"seconds";
    if(!timed && contact==0)contactBasis=zeroContactPeriod>0?"controlDeltaT":"everyStep";
    const char* radiationBasis=timed?"writeInterval":"contactPeriod";
    const char* solidEvents=followRadiation?"eachRadiation":"contactUnionRadiation";
    Foam::Info<<"THERMAL_COUPLING_POLICY writeControl="<<mode
        <<" contactBasis="<<contactBasis
        <<" radiationBasis="<<(radiationEnabled?radiationBasis:"disabled")
        <<" solidEvents="<<(hasRadiation?solidEvents:"contact")
        <<" radiationAtOutput="<<hasRadiation;
    if(timed){
        const auto divides=[](double interval,double period){
            return interval>0 &&
                gpu::sameEventTime(period,period-std::remainder(period,interval));
        };
        const double solid=followRadiation?clock.radiationPeriod:clock.contactPeriod;
        Foam::Info<<" regularSolidSpacing="<<(divides(solid,clock.outputPeriod) &&
            (!hasRadiation || divides(solid,clock.radiationPeriod)));
        if(hasRadiation)Foam::Info<<" regularRadiationSpacing="<<divides(clock.radiationPeriod,clock.outputPeriod);
    }
    Foam::Info<<Foam::nl;

    if(diagnostics::hostWarningsEnabled()){
        const auto checkFraction=[](const char* key,double value){
            if(!(value>0 && value<=1))
                WarningInFunction<<"thermalCoupling."<<key<<" = "<<value
                    <<" is outside (0, 1]. Using 1 for the interval factor."<<Foam::nl;
        };
        if(timed || contact!=0)checkFraction("solidContactCouplingInterval",contact);
        if(radiationEnabled)checkFraction("radiationCouplingFrequency",radiation);
    }
    return clock;
}

}}

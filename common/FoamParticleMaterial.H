#pragma once
#include "dictionary.H"
#include "GpuDragModel.H"
#include "GpuPrecisionTypes.H"
#include "Switch.H"
#include <cmath>
#include "error.H"
#include "GpuParticleCaloric.H"
namespace Foam
{
inline void validateParticleMaterialKeys(const dictionary& particles)
{
    for (const char* key : {"particleRho","particleCp"})
        if (particles.found(key))
            FatalErrorInFunction<<"Remove obsolete particle property "<<key
                <<". Use rhoS for density. Particle enthalpy uses the built-in alumina law."
                <<exit(FatalError);
    if (!particles.found("gpuResidentStuckModel")) return;
    const auto& wall=particles.subDict("gpuResidentStuckModel");
    for (const char* key : {"solidDensity","solidSpecificHeat","meltingTemperature","mushyRange","latentHeat"})
        if (wall.found(key))
            FatalErrorInFunction<<"Remove obsolete gpuResidentStuckModel property "<<key
                <<". Wall particles use rhoS and the built-in alumina law."<<exit(FatalError);
}
struct ParticlePhaseInput
{
    scalar density,diameter,parcelMass,injectionMass,minTemperature,maxTemperature;
    Switch transport;
    word heat;
    label heatId;
};
inline ParticlePhaseInput readParticlePhaseInput(const dictionary& d)
{
    validateParticleMaterialKeys(d);
    const auto number=[&](const char* name,const char* alias,scalar fallback)
    {
        if (d.found(name) && d.found(alias))
            FatalErrorInFunction<<"Specify only "<<name<<" or "<<alias<<exit(FatalError);
        return d.lookupOrDefault<scalar>(d.found(alias)?alias:name,fallback);
    };
    if (d.found("particleTemperatureTransport") && d.found("solveParticleTemperature"))
        FatalErrorInFunction<<"Specify only particleTemperatureTransport or solveParticleTemperature"<<exit(FatalError);
    const scalar density=d.lookupOrDefault<scalar>("rhoS",2500.0);
    if (!(density>=GPU_REAL_MIN && density<=GPU_REAL_MAX))
        FatalErrorInFunction<<"rhoS must be finite, positive and normal at solver precision"<<exit(FatalError);
    const scalar mass=d.lookupOrDefault<scalar>("parcelMass",1.0e-9);
    const word heat=d.lookupOrDefault<word>("particleGasHeatTransferModel","RanzMarshall");
    if (heat!="none" && heat!="RanzMarshall")
        FatalErrorInFunction<<"Unknown particleGasHeatTransferModel "<<heat<<exit(FatalError);
    return {density,d.lookupOrDefault<scalar>("dS",1.0e-3),mass,
        d.lookupOrDefault<scalar>("injectionParcelMass",mass),
        number("particleTMin","TpMin",300.0),number("particleTMax","TpMax",5000.0),
        d.lookupOrDefault<Switch>(d.found("solveParticleTemperature")?"solveParticleTemperature":"particleTemperatureTransport",Switch(false)),
        heat,heat=="none"?0:1};
}
}

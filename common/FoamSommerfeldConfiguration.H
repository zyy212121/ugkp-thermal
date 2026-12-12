#pragma once
#include "dictionary.H"
#include "wall/ParticleWallState.H"
#include "token.H"
#include <limits>
namespace Foam {
inline gpuThermal::ParticleWallInteractionModel readWallInteractionModel
(
    const dictionary& particles, const dictionary& model
)
{
    if (particles.found("gpuResidentStuckWallPatches", false, false))
    {
        WarningInFunction << "Ignoring obsolete gpuResidentStuckWallPatches. "
            << "Particle contact follows the gas-solid interfaces in solidRegionProperties." << nl;
    }
    if (model.found("wallInteractionModels", false, false))
    {
        FatalIOErrorInFunction(model) << "Per-patch wallInteractionModels is no longer supported. "
            << "Set wallInteractionModel once for all gas-solid interfaces." << exit(FatalIOError);
    }
    const word name = model.lookupOrDefault<word>("wallInteractionModel", "coldWall1D");
    if (name == "reboundContact") return gpuThermal::particleWallReboundContact;
    if (name == "coldWall1D" || name == "solidifyingDeposition")
        return gpuThermal::particleWallSolidifyingDeposition;
    FatalIOErrorInFunction(model) << "Unknown wallInteractionModel " << name
        << ". Expected coldWall1D, solidifyingDeposition or reboundContact." << exit(FatalIOError);
    return gpuThermal::particleWallInteractionNone;
}

inline scalar readSommerfeldThreshold(const dictionary& input,scalar fallback=20) {
    if (!input.found("sommerfeldThreshold")) return fallback;
    const ITstream& tokens=input.lookup("sommerfeldThreshold");
    if (tokens.size()==1 && tokens[0].isWord() && tokens[0].wordToken()=="false")
        return std::numeric_limits<scalar>::infinity();
    return readScalar(input.lookup("sommerfeldThreshold"));
}
inline scalar readAdhesionEnergyScale(const dictionary& input,scalar fallback=1) {
    if (!input.found("adhesionEnergyScale")) return fallback;
    const ITstream& tokens=input.lookup("adhesionEnergyScale");
    if (tokens.size()==1 && tokens[0].isWord() && tokens[0].wordToken()=="false")
        return std::numeric_limits<scalar>::infinity();
    return readScalar(input.lookup("adhesionEnergyScale"));
}
}

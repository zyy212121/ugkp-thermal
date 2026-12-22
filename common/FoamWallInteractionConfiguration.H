#pragma once
#include "dictionary.H"
#include "wall/ParticleWallState.H"
#include "token.H"
#include <initializer_list>
#include "wall/ShearDetachmentLaw.H"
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
    if (model.found("sommerfeldThreshold") || model.found("pinningThicknessFraction"))
        WarningInFunction << "Obsolete sommerfeldThreshold and pinningThicknessFraction are ignored. "
            << "coldWall1D allows deposition. Use reboundContact for rebound-only contact." << nl;
    for (const char* key : {"adhesionEnergyEfficiency", "adhesionEnergyScale"})
    {
        if (!model.found(key)) continue;
        const ITstream& tokens=model.lookup(key);
        if (!(tokens.size()==1 && tokens[0].isWord() && tokens[0].wordToken()=="false"))
            FatalIOErrorInFunction(model) << "Collision detachment has been removed. Remove "
                << key << " or set it to false. shearDetachment is independent." << exit(FatalIOError);
    }
    const word name = model.lookupOrDefault<word>("wallInteractionModel", "coldWall1D");
    if (name == "reboundContact") return gpuThermal::particleWallReboundContact;
    if (name == "coldWall1D" || name == "solidifyingDeposition")
        return gpuThermal::particleWallSolidifyingDeposition;
    FatalIOErrorInFunction(model) << "Unknown wallInteractionModel " << name
        << ". Expected coldWall1D, solidifyingDeposition or reboundContact." << exit(FatalIOError);
    return gpuThermal::particleWallInteractionNone;
}

inline ugkp::thermal::ShearDetachmentLaw readShearDetachment(const dictionary& model)
{
    ugkp::thermal::ShearDetachmentLaw law;
    if (!model.found("shearDetachment")) return law;
    const auto& input=model.subDict("shearDetachment");
    if (!input.lookupOrDefault<bool>("enabled",false)) return law;
    law.criticalStress=readScalar(input.lookup("criticalShearStress"));
    law.timeScale=readScalar(input.lookup("timeScale"));
    law.exponent=input.lookupOrDefault<scalar>("exponent",1);
    if (!law.valid())
        FatalIOErrorInFunction(input)
            << "shearDetachment requires finite positive criticalShearStress [Pa], timeScale [s] and exponent"
            << exit(FatalIOError);
    return law;
}
}

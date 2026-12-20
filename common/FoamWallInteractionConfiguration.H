#pragma once
#include "dictionary.H"
#include "wall/ParticleWallState.H"
#include "token.H"
#include "wall/ShearDetachmentLaw.H"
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
    if (model.found("sommerfeldThreshold") || model.found("pinningThicknessFraction"))
        WarningInFunction << "Obsolete sommerfeldThreshold and pinningThicknessFraction are ignored. "
            << "coldWall1D allows deposition. Use reboundContact for rebound-only contact." << nl;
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

inline scalar readAdhesionEnergyEfficiency(const dictionary& input,scalar fallback=1)
{
    const bool legacy=input.found("adhesionEnergyScale");
    if (legacy && input.found("adhesionEnergyEfficiency"))
        FatalIOErrorInFunction(input)
            << "Specify only adhesionEnergyEfficiency. Remove adhesionEnergyScale."
            << exit(FatalIOError);
    const word key=legacy ? "adhesionEnergyScale" : "adhesionEnergyEfficiency";
    if (!input.found(key)) return fallback;
    const ITstream& tokens=input.lookup(key);
    if (tokens.size()==1 && tokens[0].isWord() && tokens[0].wordToken()=="false")
        return std::numeric_limits<scalar>::infinity();
    const bool ratio = !legacy && tokens.size()==3 && tokens[0].isNumber()
        && tokens[1]==token::DIVIDE && tokens[2].isNumber() && tokens[2].number()>0;
    if (!ratio && !(tokens.size()==1 && tokens[0].isNumber()))
        FatalIOErrorInFunction(input)
            << "Expected adhesionEnergyEfficiency false, a scalar, or a fraction such as 1/10000."
            << exit(FatalIOError);
    const scalar value=ratio ? tokens[0].number()/tokens[2].number() : tokens[0].number();
    if (legacy && value!=1)
        FatalIOErrorInFunction(input)
            << "Replace adhesionEnergyScale with adhesionEnergyEfficiency = 1/oldScale "
            << "(e.g. 10000 becomes 0.0001)." << exit(FatalIOError);
    if (!(value>0 && value<=1))
        FatalIOErrorInFunction(input)
            << "adhesionEnergyEfficiency must be false or in (0,1]." << exit(FatalIOError);
    return value;
}
}

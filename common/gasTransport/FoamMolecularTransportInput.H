#pragma once
#include "FoamMolecularTransportIO.H"
namespace Foam {
class MolecularTransportInput {
    ugkwp::MolecularTransportConfiguration config_;
    autoPtr<IOdictionary> identity_;
public:
    MolecularTransportInput(const Time& time,const fvMesh& mesh,const dictionary& fluid,const ugkwp::GasModelConfiguration& gasModel){
        try{
            config_=readFoamMolecularTransport(time,mesh,fluid,gasModel.speciesNames);
            if(gasModel.mode!=ugkwp::GasMode::SingleLegacy)
                ugkwp::validateTransportMolarMasses(config_,gasModel.species);


            identity_.reset(new IOdictionary(IOobject("gasTransportIdentity",time.timeName(),mesh,IOobject::NO_READ,IOobject::AUTO_WRITE)));
            identity_().set("transportHash",Foam::word(("v1_"+std::to_string(config_.hash))));
        }catch(const std::exception& e){FatalErrorInFunction<<e.what()<<exit(FatalError);}
    }
    const ugkwp::MolecularTransportConfiguration& config()const{return config_;}
};

struct GasThermoInput
{
    scalar gamma,specificGasConstant,mu,Pr;
};

inline GasThermoInput readGasThermoInput
(
    const dictionary& fluid,const ugkwp::MolecularTransportConfiguration& model,
    const bool mixtureActive
)
{
    const dictionary& mixture=fluid.subDict("mixture");
    const dictionary& transport=mixture.subDict("transport");
    GasThermoInput out{1.4,1,gasViscosityInput(transport,model),0};
    if(model.coefficients.prandtlSpecies>=0)
    {
        if(transport.found("Pr"))
            FatalErrorInFunction<<"Remove mixture.transport.Pr for massFractionPrandtl"<<exit(FatalError);
        out.Pr=model.coefficients.prandtlCoefficients[0];
    }
    else out.Pr=readScalar(transport.lookup("Pr"));
    if(!std::isfinite(out.Pr) || !(out.Pr>0))
        FatalErrorInFunction<<"Gas Pr must be positive and finite"<<exit(FatalError);
    if(mixtureActive)return out;
    const dictionary& thermo=fluid.subDict("thermoType");
    if(word(thermo.lookup("equationOfState"))!="perfectGas" || word(thermo.lookup("thermo"))!="hConst")
        FatalErrorInFunction<<"Single-component GPU gas requires equationOfState perfectGas and thermo hConst."
            <<exit(FatalError);
    const scalar mass=readScalar(mixture.subDict("specie").lookup("molWeight"));
    const scalar cp=readScalar(mixture.subDict("thermodynamics").lookup("Cp"));
    if(!std::isfinite(mass) || !(mass>0))
        FatalErrorInFunction<<"molWeight must be finite and positive"<<exit(FatalError);
    out.specificGasConstant=constant::physicoChemical::RR.value()/mass;
    if(!std::isfinite(cp) || !(cp>out.specificGasConstant))
        FatalErrorInFunction<<"Cp must be finite and greater than the specific gas constant"<<exit(FatalError);
    out.gamma=cp/(cp-out.specificGasConstant);
    return out;
}
}

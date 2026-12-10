#pragma once
#include "fvCFD.H"
#include "MolecularTransportIO.H"
#include "../FoamMomentumTransportInput.H"

namespace Foam {

inline ugkwp::MolecularTransportConfiguration readFoamMolecularTransport
(
    const Time& time,const objectRegistry& registry,const dictionary& fluid,
    const std::vector<std::string>& speciesNames
)
{
    const auto object=ugkp::solverControls::regionalInputObject
        ("gasTransportProperties",time,registry,IOobject::READ_IF_PRESENT);
    const bool present=isFile(object.objectPath(false));
    const word source=fluid.found("thermoType")
        ? word(fluid.subDict("thermoType").lookup("transport"))
        : word(present?"ugkpGasTransport":"const");
    if(source!="const" && source!="ugkpGasTransport")
        FatalErrorInFunction<<"Unsupported thermoType.transport "<<source
            <<". Use const or ugkpGasTransport. Set viscosityModel in gasTransportProperties."
            <<exit(FatalError);
    if(!present)
    {
        if(source!="const")
            FatalErrorInFunction<<"transport ugkpGasTransport requires gasTransportProperties at "
                <<object.objectPath(false)<<exit(FatalError);
        Info<<"Gas transport: transport=const viscosityModel=const source=fluidProperties"<<nl;
        return {};
    }
    IOdictionary dict(object);
    const word viscosity(dict.lookup("viscosityModel"));
    if(source=="const" && (viscosity!="const"
        || dict.lookupOrDefault<word>("conductivityModel","constantPrandtl")!="constantPrandtl"
        || dict.lookupOrDefault<word>("diffusivityModel","const")!="const"))
        FatalErrorInFunction<<"transport const conflicts with "<<object.objectPath(false)
            <<" (viscosityModel "<<viscosity<<"). Use transport ugkpGasTransport or remove the override."
            <<exit(FatalError);
    OStringStream expanded;
    expanded.precision(std::numeric_limits<double>::max_digits10);
    static_cast<const dictionary&>(dict).write(expanded,false);
    auto config=ugkwp::parseMolecularTransport(expanded.str(),speciesNames);
    Info<<"Gas transport: transport="<<source<<" viscosityModel="<<viscosity
        <<" source="<<object.objectPath(false)<<nl;
    return config;
}

inline scalar gasViscosityInput
(
    const dictionary& transport,const ugkwp::MolecularTransportConfiguration& model
)
{
    if(model.model==ugkwp::MolecularViscosityModel::Constant)
    {
        const scalar mu=readScalar(transport.lookup("mu"));
        if(!std::isfinite(mu) || mu<0)
            FatalErrorInFunction<<"mixture.transport.mu must be finite and nonnegative"<<exit(FatalError);
        return mu;
    }
    if(transport.found("mu"))
        FatalErrorInFunction<<"Remove mixture.transport.mu for variable viscosity. "
            <<"Set the coefficients in gasTransportProperties only."<<exit(FatalError);
    return model.model==ugkwp::MolecularViscosityModel::SutherlandWilke
        ? model.species.front().muRef : model.coefficients.muCoefficients[0];
}

}

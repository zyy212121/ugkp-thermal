volVectorField rhoUs
(
    IOobject("rhoUs", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    startupVector("gasInitialRhoUs",epsS.dimensions()*rhoS.dimensions()*Us.dimensions(),[&](label i,label patch) {
        const GasSolverReal mass=GasSolverReal(startupValue(epsS,i,patch))*GasSolverReal(rhoS.value());const auto u=startupValue(Us,i,patch);
        return vector(mass*GasSolverReal(u.x()),mass*GasSolverReal(u.y()),mass*GasSolverReal(u.z()));
    })
);

volScalarField rhoEs
(
    IOobject("rhoEs", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    startupScalar("gasInitialRhoEs",epsS.dimensions()*rhoS.dimensions()*theta.dimensions(),[&](label i,label patch) {
        return GasSolverReal(startupValue(epsS,i,patch))*GasSolverReal(rhoS.value())
            *(GasSolverReal(.5)*startupSpeedSquared(startupValue(Us,i,patch))+GasSolverReal(1.5)*GasSolverReal(startupValue(theta,i,patch)));
    })
);

volScalarField rhoDs
(
    IOobject("rhoDs", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    startupScalar("gasInitialRhoDs",epsS.dimensions()*rhoS.dimensions()*dS.dimensions(),[&](label i,label patch) {
        return GasSolverReal(startupValue(epsS,i,patch))*GasSolverReal(rhoS.value())*GasSolverReal(dS.value());
    })
);

volScalarField dMeanCell
(
    IOobject("dMeanCell", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    startupScalar("gasInitialDMean",dS.dimensions(),[&](label i,label patch) {
        return GasSolverReal(startupValue(rhoDs,i,patch))
            /(GasSolverReal(startupValue(epsS,i,patch))*GasSolverReal(rhoS.value())+GasSolverReal(SMALL));
    })
);

autoPtr<volScalarField> TpPtr;
if (solveParticleTemperature)
{
    TpPtr.reset
    (
        new volScalarField
        (
            IOobject("Tp", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
            mesh
        )
    );
}
else
{
    TpPtr.reset
    (
        new volScalarField
        (
            IOobject("Tp", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
            Tgas
        )
    );
}

volScalarField& Tp = TpPtr();

#include "FoamParticleEnthalpyField.inc"

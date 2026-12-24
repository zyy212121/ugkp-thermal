const auto phaseInput=Foam::readParticlePhaseInput(ugkwpProps);
autoPtr<GpuDragModel> gpuDragModel = GpuDragModel::New(ugkwpProps);
const word& particleGasHeatTransferModel=phaseInput.heat;
const label particleGasHeatTransferModelId=phaseInput.heatId;

Info<< "GPU particle forces: dragModel=" << gpuDragModel->modelName()
    << " particleGasHeatTransferModel=" << particleGasHeatTransferModel
    << " gravity=" << g.value() << " m/s^2" << nl;

Switch solveParticleTemperature(phaseInput.transport);
dimensionedScalar TpMin("TpMin",dimTemperature,phaseInput.minTemperature);
dimensionedScalar TpMax("TpMax",dimTemperature,phaseInput.maxTemperature);
dimensionedScalar rhoS("rhoS",dimDensity,phaseInput.density);
dimensionedScalar dS("dS",dimLength,phaseInput.diameter);
dimensionedScalar injectionParcelMass("injectionParcelMass",dimMass,phaseInput.injectionMass);

volScalarField epsS
(
    IOobject("epsilonS", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volVectorField Us
(
    IOobject("Us", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField theta
(
    IOobject("theta", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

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


ugkp::boundary::foam::validateParticleInletInput(ugkwpProps,epsS,gpuScheduling.pureGasOnly);

const label gpuResidentParticleCapacity =
    gpuScheduling.particleCapacity;

const label gpuResidentMaxFaceWalkHops =
    gpuScheduling.maxFaceWalkHops;

const scalar epsSMinStrict =
    ugkwpProps.lookupOrDefault<scalar>("epsSMin", 1.0e-12);
const scalar thetaMinStrict =
    ugkwpProps.lookupOrDefault<scalar>("thetaMin", SMALL);
const scalar TpMinStrict = max(TpMin.value(), SMALL);
const scalar TpMaxStrict = max(TpMax.value(), TpMinStrict + SMALL);
const scalar dMinStrict =
    max(ugkwpProps.lookupOrDefault<scalar>("dMin", dS.value()), SMALL);
const scalar dMaxStrict =
    max(ugkwpProps.lookupOrDefault<scalar>("dMax", dS.value()), dMinStrict);
const scalar dnStrict =
    readParticleDiameterShape(ugkwpProps);
const scalar gpuResidentInjectionTheta =
    max
    (
        ugkwpProps.lookupOrDefault<scalar>
        (
            "gpuResidentInjectionTheta",
            scalar(15000)
        ),
        scalar(0)
    );
const scalar gpuResidentInjectionTp =
    min
    (
        max
        (
            ugkwpProps.lookupOrDefault<scalar>
            (
                "gpuResidentInjectionTp",
                TpMinStrict
            ),
            TpMinStrict
        ),
        TpMaxStrict
    );


auto initialiseGasParticles = [&](GpuParticleResidentSolver& resident)
{
    resident.initialise
    (
        runTime,
        mesh,
        rho,
        rhoU,
        rhoE,
        U,
        p,
        Tgas,
        epsS,
        rhoUs,
        rhoEs,
        rhoDs,
        rhoHp,
        Us,
        theta,
        Tp,
        dMeanCell,
        injectionParcelMass.value(),
        gpuResidentParticleCapacity,
        gpuResidentMaxFaceWalkHops,
        gpuResidentSeed,
        gammaG.value(),
        Rgas.value(),
        true,
        rhoS.value(),
        solveParticleTemperature,
        particleGasHeatTransferModelId,
        muG.value(),
        PrG.value(),
        gasFluxScheme,
        gasReconstruction,
        gasLimiter,
        gasTimeIntegrator,
        gasTurbulenceModel,
        lesDeltaCoeff,
        turbulentPrandtl,
        waleCw,
        smagorinskyCs,
        dS.value(),
        dMinStrict,
        dMaxStrict,
        dnStrict,
        gpuResidentInjectionTheta,
        gpuResidentInjectionTp,
        rhoMinStrict,
        TgasMinStrict,
        epsSMinStrict,
        thetaMinStrict,
        TpMinStrict,
        TpMaxStrict,
        gpuDragModel->modelId(),
        gpuDragModel->residualRe(),
        g.value(),
        gpuScheduling,
        ugkwpProps
        , &sharedGasModel
    );
    configureResidentSst(resident);

    resident.configureMolecularTransport(molecularTransport.config());
    resident.configureBoundaryLayer(boundaryLayerInput, runTime, mesh, Tgas);
    resident.configureParticleGasDynamics(ugkwpProps);
};

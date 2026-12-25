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

#include "../gasShared/initialiseConservativeParticles.H"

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

SharedGasModelInput sharedGasModel(runTime, mesh);

IOdictionary fluidPropertiesFile
(
    IOobject
    (
        "fluidProperties",
        runTime.constant(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE
    )
);

const dictionary& physicalProperties = fluidPropertiesFile;
const dictionary momentumTransportProperties =
    ugkp::solverControls::readMomentumTransport(runTime,mesh,physicalProperties);
const dictionary fvSchemesDict = ugkp::solverControls::readGasNumericsDictionary(runTime,mesh.name());
const dictionary& fvSolutionDict = mesh.solution().dict();
const dictionary* gpuSolutionControls =
    fvSolutionDict.found("UGKP")
  ? &fvSolutionDict.subDict("UGKP")
  : nullptr;

MolecularTransportInput molecularTransport(runTime,mesh,physicalProperties,sharedGasModel.model());
const auto gasThermoInput=Foam::readGasThermoInput
    (physicalProperties,molecularTransport.config(),sharedGasModel.active());
const scalar gammaGasValue=gasThermoInput.gamma;
const scalar specificGasConstantValue=gasThermoInput.specificGasConstant;
const scalar gasMuValue=gasThermoInput.mu;
const scalar gasPrValue=gasThermoInput.Pr;

const scalar rhoMinValue =
    gpuSolutionControls
  ? gpuSolutionControls->lookupOrDefault<scalar>("rhoMin", 1.0e-12)
  : scalar(1.0e-12);
const scalar gasTMinValue =
    gpuSolutionControls
  ? gpuSolutionControls->lookupOrDefault<scalar>("TMin", SMALL)
  : gasTemperatureFallback;

dimensionedScalar gammaG("gamma", dimless, gammaGasValue);
dimensionedScalar Rgas
(
    "R",
    dimensionSet(0, 2, -2, -1, 0, 0, 0),
    specificGasConstantValue
);
dimensionedScalar muG
(
    "mu",
    dimensionSet(1, -1, -1, 0, 0, 0, 0),
    gasMuValue
);
dimensionedScalar PrG("Pr", dimless, gasPrValue);
dimensionedScalar rhoMinG
(
    "rhoMin",
    dimensionSet(1, -3, 0, 0, 0, 0, 0),
    rhoMinValue
);
dimensionedScalar TgasMinG("TMin", dimTemperature, gasTMinValue);

const GasNumericsConfiguration gasNumerics =
    readGasNumericsConfiguration(fvSchemesDict);
const word gasFluxSchemeName = gasNumerics.gasFluxSchemeName;
const word gasReconstructionName = gasNumerics.gasReconstructionName;
const word gasLimiterName = gasNumerics.gasLimiterName;
const word gasTimeIntegratorName = gasNumerics.gasTimeIntegratorName;
const label gasFluxScheme = gasNumerics.gasFluxScheme;
const label gasReconstruction = gasNumerics.gasReconstruction;
const label gasLimiter = gasNumerics.gasLimiter;
const label gasTimeIntegrator = gasNumerics.gasTimeIntegrator;

#include "FoamGasTurbulenceControls.H"

if (momentumTransportProperties.lookupOrDefault<word>("simulationType","laminar")=="laminar")
{
    sstWallTreatmentName=momentumTransportProperties.lookupOrDefault<word>("wallTreatment","lowRe");
    if (sstWallTreatmentName=="boundaryLayer") sstWallTreatment=2;
    else if (sstWallTreatmentName!="lowRe")
        FatalErrorInFunction << "Laminar wallTreatment supports lowRe or boundaryLayer" << exit(FatalError);
}

BoundaryLayerInput boundaryLayerInput
(
    momentumTransportProperties, sharedGasModel.model(), gasTurbulenceModel,
    gpuScheduling.pureGasOnly, turbulentPrandtl
);
boundaryLayerInput.configureSolverControls(runTime,mesh.name());
if (boundaryLayerInput.active())
{
    sstWallTreatment = 2;
    sstWallTreatmentName = "boundaryLayer";
}

sharedGasModel.validateNumerics
(
    gasFluxScheme, gasReconstruction, gasLimiter, gasTimeIntegrator,
    gasTurbulenceModel,
    !gpuScheduling.pureGasOnly,
    sstWallTreatment,
    boundaryLayerInput.model(),
    true
);

uniformDimensionedVectorField g
(
    IOobject
    (
        "g",
        runTime.constant(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::NO_WRITE
    ),
    dimensionedVector("g", dimAcceleration, vector::zero)
);

if
(
    !finiteScalar(g.value().x())
 || !finiteScalar(g.value().y())
 || !finiteScalar(g.value().z())
)
{
    FatalErrorInFunction
        << "constant/g must contain a finite vector; current value is "
        << g.value() << exit(FatalError);
}

volVectorField U
(
    IOobject("U", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField p
(
    IOobject("p", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField Tgas
(
    IOobject
    (
        "T",
        runTime.timeName(),
        mesh,
        IOobject::MUST_READ,
        IOobject::AUTO_WRITE
    ),
    mesh
);

volScalarField rho
(
    IOobject
    (
        "rho",
        runTime.timeName(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE
    ),
    p/(max(Tgas, TgasMinG)*Rgas)
);

volScalarField nut
(
    IOobject
    (
        "nut",
        runTime.timeName(),
        mesh,
        IOobject::NO_READ,
        IOobject::AUTO_WRITE
    ),
    mesh,
    dimensionedScalar
    (
        "zeroNut",
        dimensionSet(0, 2, -1, 0, 0, 0, 0),
        scalar(0)
    ),
    zeroGradientFvPatchScalarField::typeName
);

volScalarField k
(
    IOobject("k", runTime.timeName(), mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("k0", dimensionSet(0, 2, -2, 0, 0, 0, 0), sstKMin),
    zeroGradientFvPatchScalarField::typeName
);

volScalarField omega
(
    IOobject("omega", runTime.timeName(), mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar("omega0", dimless/dimTime, sstOmegaMin),
    zeroGradientFvPatchScalarField::typeName
);

#include "../gasShared/initialiseConservativeGas.H"

const volScalarField* sstWallDistancePtr = nullptr;
if (gasTurbulenceModel == 3)
{
    sstWallDistancePtr = &wallDist::New(mesh).y();
    Info<< "Gas turbulence: RAS kOmegaSST, explicit resident CUDA; "
        << "wallTreatment=" << sstWallTreatmentName
        << " wallKappa=" << sstWallKappa
        << " wallE=" << sstWallE
        << " wallCmu=" << sstWallCmu
        << "; kMin=" << sstCoefficients.minimumK
        << " omegaMin=" << sstCoefficients.minimumOmega
        << nl;
}

const scalar rhoMinStrict = rhoMinG.value();
const scalar TgasMinStrict = TgasMinG.value();

const auto gasScalarSolvers=ugkp::gasNumerics::readGasScalarSolverControls<GasSolverReal>
    (ugkp::solverControls::startupScheme(runTime),mesh.name());
const auto configureResidentSst = [&](auto& resident)
{
    resident.configureGasScalarSolvers(gasScalarSolvers);
    if (gasTurbulenceModel != 3)
    {
        return;
    }
    if (sstWallDistancePtr == nullptr)
    {
        FatalErrorInFunction
            << "SST wall-distance geometry was not constructed."
            << exit(FatalError);
    }
    resident.configureSst
    (
        mesh,
        k,
        omega,
        *sstWallDistancePtr,
        sstCoefficients.sigmaK1,
        sstCoefficients.sigmaK2,
        sstCoefficients.sigmaOmega1,
        sstCoefficients.sigmaOmega2,
        sstCoefficients.beta1,
        sstCoefficients.beta2,
        sstCoefficients.betaStar,
        sstCoefficients.gamma1,
        sstCoefficients.gamma2,
        sstCoefficients.a1,
        sstCoefficients.b1,
        sstCoefficients.productionLimit,
        sstCoefficients.minimumK,
        sstCoefficients.minimumOmega,
        sstWallTreatment,
        sstWallKappa,
        sstWallE,
        sstWallCmu
    );
};

auto initialiseGas = [&](GpuGasResidentSolver& resident)
{
    resident.initialise
    (
        mesh,
        rho,
        rhoU,
        rhoE,
        U,
        p,
        Tgas,
        gpuScheduling.maxFaceWalkHops,
        gpuResidentSeed,
        gammaG.value(),
        Rgas.value(),
        true,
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
        g.value(),
        rhoMinStrict,
        TgasMinStrict,
        gpuScheduling,
        &sharedGasModel
    );
    configureResidentSst(resident);
    resident.configureMolecularTransport(molecularTransport.config());
    resident.configureBoundaryLayer(boundaryLayerInput, runTime, mesh, Tgas);
};

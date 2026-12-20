(void)ugkp::solverControls::startupScheme(runTime);

Info<< "GPU precision=" << ugkp::precision::compiledBits << " (fixed at startup)" << nl;
std::string precisionError;
if (!ugkp::precision::checkRestartPrecision(runTime.timePath().c_str(), precisionError))
{
    SeriousError<< precisionError << nl;
    return 2;
}

const label progressLogInterval =
    ugkwp::logging::progressLogInterval(runTime.controlDict());
Info<< applicationDescription << nl;
#include "createMesh.H"
#include "../gasUGKP/createFields.H"
ugkp::boundary::foam::validateParticleInletInput(ugkwpProps,epsS,gpuScheduling.pureGasOnly);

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

const label gpuResidentParticleCapacity =
    gpuScheduling.particleCapacity;

const scalar gpuResidentSeedInput =
    ugkwpProps.lookupOrDefault<scalar>
    (
        "gpuResidentRandomSeed",
        12345.0
    );
const unsigned long long gpuResidentSeed =
    static_cast<unsigned long long>(max(gpuResidentSeedInput, scalar(0)));

const label gpuResidentMaxFaceWalkHops =
    gpuScheduling.maxFaceWalkHops;

const scalar epsSMinStrict =
    ugkwpProps.lookupOrDefault<scalar>("epsSMin", 1.0e-12);
const scalar thetaMinStrict =
    ugkwpProps.lookupOrDefault<scalar>("thetaMin", SMALL);
const scalar rhoMinStrict = rhoMinG.value();
const scalar TgasMinStrict = TgasMinG.value();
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


using GasSolverReal=typename std::conditional<ugkp::precision::compiledBits==32,float,double>::type;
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
        sstB1,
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
        gpuResidentMaxFaceWalkHops,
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

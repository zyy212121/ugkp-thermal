#ifndef readGpuGasConfiguration_H
#define readGpuGasConfiguration_H

#include "GpuSchedulingConfiguration.H"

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

IOdictionary particlePropertiesFile
(
    IOobject
    (
        "particleProperties",
        runTime.constant(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE
    )
);

IOdictionary schedulingPropertiesFile
(
    IOobject
    (
        "schedulingProperties",
        runTime.constant(),
        mesh,
        IOobject::MUST_READ,
        IOobject::NO_WRITE
    )
);

const dictionary& physicalProperties = fluidPropertiesFile;
const dictionary momentumTransportProperties =
    ugkp::solverControls::readMomentumTransport(runTime,mesh,physicalProperties);
const dictionary& ugkwpProps = particlePropertiesFile;
const GpuSchedulingConfiguration gpuScheduling =
    readGpuSchedulingConfiguration(schedulingPropertiesFile,
        ugkp::solverControls::readParticleTrackingMaxFaceWalkHops(runTime,mesh.name()));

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
  : ugkwpProps.lookupOrDefault<scalar>("TgasMin", SMALL);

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

#endif

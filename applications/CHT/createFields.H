#ifndef createFields_H
#define createFields_H

#include "readGpuGasConfiguration.H"

const auto phaseInput=Foam::readParticlePhaseInput(ugkwpProps);
autoPtr<GpuDragModel> gpuDragModel = GpuDragModel::New(ugkwpProps);
const word& particleGasHeatTransferModel=phaseInput.heat;
const label particleGasHeatTransferModelId=phaseInput.heatId;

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

if (g.dimensions() != dimAcceleration)
{
    FatalErrorInFunction
        << "constant/g must have acceleration dimensions "
        << dimAcceleration << "; current dimensions are "
        << g.dimensions() << exit(FatalError);
}

Info<< "GPU particle forces: dragModel=" << gpuDragModel->modelName()
    << " particleGasHeatTransferModel=" << particleGasHeatTransferModel
    << " gravity=" << g.value() << " m/s^2" << nl;

Switch solveParticleTemperature(phaseInput.transport);
dimensionedScalar TpMin("TpMin",dimTemperature,phaseInput.minTemperature);
dimensionedScalar TpMax("TpMax",dimTemperature,phaseInput.maxTemperature);
dimensionedScalar rhoS("rhoS",dimDensity,phaseInput.density);
dimensionedScalar dS("dS",dimLength,phaseInput.diameter);
dimensionedScalar injectionParcelMass("injectionParcelMass",dimMass,phaseInput.injectionMass);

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

IOobject kFieldHeader
(
    "k",
    runTime.timeName(),
    mesh,
    IOobject::READ_IF_PRESENT,
    IOobject::NO_WRITE,
    false
);
IOobject omegaFieldHeader
(
    "omega",
    runTime.timeName(),
    mesh,
    IOobject::READ_IF_PRESENT,
    IOobject::NO_WRITE,
    false
);
if
(
    gasTurbulenceModel == 3
 && (!kFieldHeader.headerOk() || !omegaFieldHeader.headerOk())
)
{
    FatalErrorInFunction
        << "kOmegaSST requires readable volScalarField files k and omega "
        << "at time " << runTime.timeName() << exit(FatalError);
}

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
#include "../gasShared/initialiseConservativeParticles.H"

#endif

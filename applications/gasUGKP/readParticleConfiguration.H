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

const dictionary& ugkwpProps = particlePropertiesFile;
const GpuSchedulingConfiguration gpuScheduling =
    readGpuSchedulingConfiguration(schedulingPropertiesFile,
        ugkp::solverControls::readParticleTrackingMaxFaceWalkHops(runTime,mesh.name()));

const scalar gasTemperatureFallback=ugkwpProps.lookupOrDefault<scalar>("TgasMin", SMALL);
const scalar gpuResidentSeedInput =
    ugkwpProps.lookupOrDefault<scalar>
    (
        "gpuResidentRandomSeed",
        12345.0
    );
const unsigned long long gpuResidentSeed =
    static_cast<unsigned long long>(max(gpuResidentSeedInput, scalar(0)));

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

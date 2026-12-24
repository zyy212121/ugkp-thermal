#define UGKWP_STEADY_APPLICATION 1
#include "SteadyRestartState.H"
#include "../gasShared/FoamGasIncludes.H"
#include "FoamGasSteadyControls.H"
#include "SteadyGasInput.H"

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    const char* applicationDescription = "gasUGKPSteady: pure gas local pseudo-time solver";
    #include "../gasShared/openGasCase.H"
    ugkp::steady::validateGasOnly(runTime,mesh);
    const auto gpuScheduling=readGasOnlySchedulingConfiguration(schedulingPropertiesFile);
    const scalar gasTemperatureFallback=SMALL;
    const unsigned long long gpuResidentSeed=0;
    #include "../gasShared/initialiseGasCase.H"

    GpuGasResidentSolver resident;
    initialiseGas(resident);
    #include "steadyGasLoop.H"
    Info<< "End" << nl;
    return 0;
}

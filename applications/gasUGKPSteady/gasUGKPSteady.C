#define UGKWP_STEADY_APPLICATION 1
#include "SteadyRestartState.H"
#include "../gasShared/FoamGasIncludes.H"
#include "FoamGasSteadyControls.H"
#include "FoamPhysicalAdvanceTime.H"

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    const char* applicationDescription =
        "gasUGKPSteady: gas LTS / physical-step particle statistical steady solver";
    #include "../gasShared/initialiseGasCase.H"

    if (gpuScheduling.pureGasOnly)
    {
        GpuGasResidentSolver resident;
        initialiseGas(resident);
        #include "steadyGasLoop.H"
        if (sharedGasModel.active()) Info<< "End" << nl;
        return 0;
    }

    GpuParticleResidentSolver resident;
    initialiseGasParticles(resident);
    #include "steadyParticleLoop.H"
    return 0;
}


#include "../../../common/thermal/GpuResidentStrict.cu"
#include "ChtRestartSnapshot.cuh"
#include "../../../common/GpuGasLaunchConfiguration.cuh"

void ugkp::gpu::fitChtGasBlocks(WorkPlan& work,int turbulenceModel)
{
    fitGasAdvanceBlocks<DeviceState>(work,turbulenceModel);
}

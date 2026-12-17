#pragma once
#include "GpuPackingMassGrid.cuh"

__device__ int checkedMobilePackingCount
(
    const DeviceState& s,
    const int* count
)
{
    const int value = *count;
    if (value < 0 || value > s.nCells)
    {
        asm("trap;");
    }
    return value;
}

__global__ void clearMobilePackingMomentsKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    measurePackingMassGrid(s.pm,s.pStatus,n,&s.reception.massGridLow,&s.reception.massGridHigh);
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }
    if (c == 0)
    {
        s.reception.freeFlightsReady = s.reception.next != nullptr;
        if constexpr (splitPackingFlightPreview)
            s.reception.deferInteriorFlight=s.reception.flightInventoryRequired!=0;
        s.reception.flightInventoryRequired = 0;
        if constexpr (splitPackingFlightPreview)
        {
            if (s.reception.crossings) s.reception.crossings[0] = 0;
        }
        *s.packingDirectorySize = 0;
        *s.mobilePackingActiveCellCount = 0;
        *s.mobilePackingCorrectionCellCount = 0;
    }
    s.mobilePackingRho[c] = GPU_OPERATOR_R(0.0);
    s.packingStuckRho[c] = GPU_OPERATOR_R(0.0);
    s.reception.mass[c] = 0;
    s.mobilePackingPredictedMass[c] = GPU_OPERATOR_R(0.0);
    s.packingCellCount[c] = 0;
    s.mobilePackingActiveCellMask[c] = 0;
    s.mobilePackingCorrectionCellMask[c] = 0;
    s.collisionalPressure[c] = GPU_OPERATOR_R(0.0);
    s.pressureKickScale[c] = GPU_OPERATOR_R(0.0);
    s.pressureDeltaMomX[c] = GPU_OPERATOR_R(0.0);
    s.pressureDeltaMomY[c] = GPU_OPERATOR_R(0.0);
    s.pressureDeltaMomZ[c] = GPU_OPERATOR_R(0.0);
}

__device__ void seedMobilePackingActivity(DeviceState& s, const int c)
{
    if (atomicCAS(&s.mobilePackingActiveCellMask[c], 0, 1) != 0)
    {
        return;
    }
    const int activeSlot = atomicAdd(s.mobilePackingActiveCellCount, 1);
    if (activeSlot < s.nCells)
    {
        s.mobilePackingActiveCellList[activeSlot] = c;
    }
}

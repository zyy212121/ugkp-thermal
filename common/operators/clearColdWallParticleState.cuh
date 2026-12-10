#pragma once
#include <type_traits>

__device__ void clearColdWallParticleState
(
    DeviceState& s,
    const int particleI
)
{
    if (s.coldWallSolidificationEnabled == 0)
    {
        return;
    }
    Foam::gpuWall::setColdProfileRemainder(s,particleI,GPU_OPERATOR_REAL(0));
    const int nodeBase = Foam::gpuWall::coldWallSlot(s,particleI)*Foam::gpuThermal::coldWallAxialNodeCount;
    const int ringBase = Foam::gpuWall::coldWallSlot(s,particleI)*Foam::gpuThermal::coldWallRadialRingCount;
    for (int node = 0; node < Foam::gpuThermal::coldWallAxialNodeCount; ++node)
    {
        s.pColdNodeSpecificEnthalpy[nodeBase + node] = 0.0;
    }
    for (int ring = 0; ring < Foam::gpuThermal::coldWallRadialRingCount; ++ring)
    {
        s.pColdRingSolidMass[ringBase + ring] = 0.0;
    }
    s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,particleI)] = 0.0;
    s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)] = 0.0;
}

__device__ void initialiseColdWallParticleState
(
    DeviceState& s,
    const int particleI,
    const GPU_OPERATOR_REAL temperatureK
)
{
    if
    (
        s.pColdNodeSpecificEnthalpy == nullptr
     || s.pColdRingSolidMass == nullptr
     || s.pColdFrozenArea == nullptr
     || s.pColdContactAge == nullptr
    )
    {
        asm("trap;");
    }
    GPU_OPERATOR_REAL nodeEnthalpy[Foam::gpuThermal::coldWallAxialNodeCount];
    GPU_OPERATOR_REAL ringSolidMass[Foam::gpuThermal::coldWallRadialRingCount];
    Foam::gpuThermal::initialiseColdWallProfile
    (
        nodeEnthalpy,
        ringSolidMass,
        temperatureK,
        s.coldWallSolidificationParameters
    );
    ugkp::beginColdWallEnthalpy(s, particleI, temperatureK, nodeEnthalpy[0]);
    const int nodeBase = Foam::gpuWall::coldWallSlot(s,particleI)*Foam::gpuThermal::coldWallAxialNodeCount;
    const int ringBase = Foam::gpuWall::coldWallSlot(s,particleI)*Foam::gpuThermal::coldWallRadialRingCount;
    for (int node = 0; node < Foam::gpuThermal::coldWallAxialNodeCount; ++node)
    {
        s.pColdNodeSpecificEnthalpy[nodeBase + node] =
            static_cast<typename std::remove_reference<decltype(s.pColdNodeSpecificEnthalpy[0])>::type>(nodeEnthalpy[node]);
    }

    for (int ring = 0; ring < Foam::gpuThermal::coldWallRadialRingCount; ++ring)
    {
        s.pColdRingSolidMass[ringBase + ring] = 0.0;
    }
    s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,particleI)] = 0.0;
    s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)] = 0.0;
}

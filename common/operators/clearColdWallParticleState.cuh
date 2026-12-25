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
    Foam::gpuWall::setColdReboundEnergy(s,particleI,GPU_OPERATOR_REAL(0));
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

// Specific heat (J/kg) added uniformly to the cold-wall profile of a particle in contact;
// FP32 keeps the rounding in the profile remainder, as the paired gas heat does.
__device__ inline void addColdWallProfileHeat(DeviceState& s, const int particleI, const GpuReal heat)
{
    if (heat == 0) return;
    if (!(heat > 0)) { invalidColdContact(s,particleI,heat); return; }
    const int slot = Foam::gpuWall::coldWallSlot(s, particleI);
    GpuReal* remainder = nullptr;
    if constexpr (sizeof(GpuReal) == sizeof(float))
        remainder = s.pColdProfileRemainder + slot;
    const auto result = ugkwp::publishColdWallUniformSpecificHeat
    (
        s.pColdNodeSpecificEnthalpy + slot*Foam::gpuThermal::coldWallAxialNodeCount,
        Foam::gpuThermal::coldWallAxialNodeCount, heat, remainder
    );
    if (!result.valid) invalidColdContact(s,particleI,heat);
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

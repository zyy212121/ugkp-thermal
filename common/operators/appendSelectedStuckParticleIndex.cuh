#pragma once

__device__ void appendSelectedStuckParticleIndex
(
    DeviceState& s,
    const int i
)
{
    if (s.pStuck[i] == 0)
    {
        return;
    }

    const int slot = atomicAdd(s.compactCountDevice, 1);
    if (slot < 0 || slot >= s.particleCapacity)
    {
        asm("trap;");
    }
    ugkp::particleSlotScratch(s)[slot] = i;
}

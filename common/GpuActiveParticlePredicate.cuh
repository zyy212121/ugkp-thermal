#pragma once
#include "wall/GpuColdWall1DHandles.cuh"

struct ActiveParticleIndexPredicate
{
    DeviceState* state;

    __device__ bool operator()(const int i) const
    {
        const DeviceState& s = *state;
        const int activeCount = *s.particleCountDevice;
        if (i < 0 || i >= activeCount || i >= s.particleCapacity) return false;
        const int c = s.pCellId[i];
        const bool keep = s.pStatus[i] == 1 && c >= 0 && c < s.nCells;
        if (!keep) Foam::gpuWall::releaseColdWall1DHandle(s, i);
        return keep;
    }
};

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

inline cudaError_t selectActiveParticleIndices(DeviceState* s,void* storage,cudaStream_t stream)
{
    return cub::DeviceSelect::If
    (
        storage,s->compactSelectTempBytes,thrust::counting_iterator<int>(0),
        s->sortedParticleIndex,s->compactCountDevice,s->particleCapacity,
        ActiveParticleIndexPredicate{s->deviceState},stream
    );
}

inline int allocateParticleDirectoryScratch(DeviceState* s)
{
    const auto scan=cub::DeviceScan::ExclusiveSum
    (
        nullptr,s->cellScanTempBytes,s->cellParticleCount,s->cellParticleOffset,s->nCells+1
    );
    if (scan!=cudaSuccess)
    {
        setLastError("query cell scan temporary storage",scan);
        return 1;
    }
    if (allocate(s->cellScanTempStorage,s->cellScanTempBytes,"cudaMalloc strict cellScanTempStorage"))
        return 1;
    if (s->csrCellLocalPathEnabled || s->particleCapacity<=0) return 0;

    const auto select=selectActiveParticleIndices(s,nullptr,nullptr);
    if (select!=cudaSuccess)
    {
        setLastError("query particle DeviceSelect temporary storage",select);
        return 1;
    }
    return allocate(s->compactSelectTempStorage,s->compactSelectTempBytes,"cudaMalloc strict compactSelectTempStorage");
}

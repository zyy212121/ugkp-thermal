#pragma once
#include "HeavyDirectoryKind.H"




inline HeavyDirectoryKind currentPreTransportDirectoryKind(const DeviceState* s)
{
    if (s->useSplitPreDirectory == 0) return HeavyDirectoryKind::full;
    return s->preInjectionSegmentActive == 0
        ? HeavyDirectoryKind::baseOnly : HeavyDirectoryKind::splitBaseAndInjection;
}

inline HeavyDirectoryKind fullParticleDirectoryKind()
{
    return HeavyDirectoryKind::full;
}

inline HeavyDirectoryKind splitParticleDirectoryKind()
{
    return HeavyDirectoryKind::splitBaseAndInjection;
}

inline bool splitParticleDirectoryEnabled(const DeviceState* s)
{
    return s->csrSplitPreDirectoryEnabled != 0;
}

inline void selectParticleDirectory(DeviceState* s, const bool split)
{
    s->useSplitPreDirectory = split ? 1 : 0;
    s->preInjectionSegmentActive = split ? 1 : 0;
}

inline int clearParticleInjectionBins(DeviceState* s, const int grid, const int block,cudaStream_t stream=nullptr)
{
    clearParticleCellBinsKernel<<<grid, block,0,stream>>>(s->deviceState);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { setLastError("clear split-Dpre injection bins launch", err); return 1; }
    return 0;
}

inline int initialiseParticleInjectionWrites(DeviceState* s, const int grid, const int block,cudaStream_t stream=nullptr)
{
    initialiseParticleCellWritesKernel<<<grid, block,0,stream>>>(s->deviceState);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { setLastError("initialise split-Dpre injection writes launch", err); return 1; }
    return 0;
}

inline int prepareParticleDirectoryTasks(DeviceState* s, const int block,
    const HeavyDirectoryKind kind,
    CsrReductionTaskSource source=CsrReductionTaskSource::fullIndexed)
{
    return prepareCsrSegmentedReductionTasks(s,block,kind,source);
}

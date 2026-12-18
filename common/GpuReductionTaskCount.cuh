#pragma once
#include "GpuHardwareReductionTile.cuh"
#include "HeavyDirectoryKind.H"

__device__ __forceinline__ int csrReductionTileParticles
(
    const DeviceState& s,
    const int directoryKind
)
{
    long long totalParticles = 0;
    if (directoryKind == static_cast<int>(HeavyDirectoryKind::baseOnly))
    {
        totalParticles = s.preBaseCellOffset[s.nCells];
    }
    else if
    (
        directoryKind
     == static_cast<int>(HeavyDirectoryKind::splitBaseAndInjection)
    )
    {
        totalParticles =
            static_cast<long long>(s.preBaseCellOffset[s.nCells])
          + static_cast<long long>(s.cellParticleOffset[s.nCells]);
    }
    else
    {
        totalParticles = s.cellParticleOffset[s.nCells];
    }

    const int threshold = particleReductionTile(totalParticles, s.reductionBlockThreads,
        s.multiprocessorCount, s.lightBlocksPerSm);
    if (threshold == 0) asm("trap;");
    return threshold;
}


__global__ void countCsrReductionTasksKernel(DeviceState* sp, const int directoryKind)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c > s.nCells) return;
    const int tile = csrReductionTileParticles(s, directoryKind);
    if (c == 0)
    {
        s.csrHeavyCellThreshold = tile;
        s.csrHeavyTileParticles = tile;
        s.csrReductionDirectoryKind = directoryKind;
    }
    if (c == 0)
    {
        *s.csrHeavyCellCount = 0;
        *s.csrHeavyTaskCount = 0;
    }
    if (c == s.nCells)
    {
        s.csrCellTaskCount[c] = 0;
        return;
    }
    if (tile <= 0) asm("trap;");
    if (directoryKind == static_cast<int>(HeavyDirectoryKind::full))
    {
        const int count = ugkp::particleCellCount(s, c);
        s.csrCellTaskCount[c] = reductionTileCount(count, tile);
        return;
    }
    const int baseCount = ugkp::particleBaseCount(s, c);
    const int baseTasks = reductionTileCount(baseCount, tile);
    if (directoryKind == static_cast<int>(HeavyDirectoryKind::baseOnly))
    {
        s.csrCellTaskCount[c] = baseTasks;
        return;
    }
    const int injectionCount = ugkp::particleCellCount(s, c);
    const int totalCount = baseCount + injectionCount;
    s.csrCellTaskCount[c] = reductionTileCount(totalCount, tile);
}

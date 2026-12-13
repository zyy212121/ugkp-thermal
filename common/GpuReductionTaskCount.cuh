#pragma once

__global__ void countCsrReductionTasksKernel(DeviceState* sp, const int GPU_DIRECTORY_SELECTOR)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c > s.nCells) return;
#if GPU_DIRECTORY_OWNS_TILE_POLICY
    const int tile = csrReductionTileParticles(s, GPU_DIRECTORY_SELECTOR);
    if (c == 0)
    {
        s.csrHeavyCellThreshold = tile;
        s.csrHeavyTileParticles = tile;
        s.csrReductionDirectoryKind = GPU_DIRECTORY_SELECTOR;
    }
#endif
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
#if !GPU_DIRECTORY_OWNS_TILE_POLICY
    const int tile = s.csrHeavyTileParticles;
#endif
    if (tile <= 0) asm("trap;");
    if (GPU_DIRECTORY_SELECTOR == GPU_DIRECTORY_FULL)
    {
        const int count = ugkp::particleCellCount(s, c);
        s.csrCellTaskCount[c] = reductionTileCount(count, tile);
        return;
    }
    const int baseCount = ugkp::particleBaseCount(s, c);
#if GPU_DIRECTORY_HAS_BASE_ONLY
    const int baseTasks = reductionTileCount(baseCount, tile);
    if (GPU_DIRECTORY_SELECTOR == static_cast<int>(HeavyDirectoryKind::baseOnly))
    {
        s.csrCellTaskCount[c] = baseTasks;
        return;
    }
#endif
    const int injectionCount = ugkp::particleCellCount(s, c);
    const int totalCount = baseCount + injectionCount;
    s.csrCellTaskCount[c] = reductionTileCount(totalCount, tile);
}

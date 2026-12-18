#pragma once

template<class BeforeSampling>
int launchResidentCollisionPool
(
    DeviceState* s,
    const int grid,
    const int block,
    const int particleGrid,
    const GPU_OPERATOR_TIME dt,
    cudaStream_t stream,
    BeforeSampling&& beforeSampling
)
{
    if (!s->csrCellLocalPathEnabled && binParticlesByCell(s, block) != 0) return 1;
    const int directory = s->csrCellLocalPathEnabled
        ? static_cast<int>(currentPreTransportDirectoryKind(s)) : 0;
    const size_t poolSharedBytes = 6u*static_cast<size_t>((block + 31)/32)*sizeof(GpuReal);
    if (launchCollisionCellCentral(s, block, directory, stream)) return 1;
    launchClearPoissonThermalPool(s, grid, block, stream, dt, directory);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("clearPoissonThermalPoolKernel launch", err);
        return 1;
    }
    if (particleGrid <= 0) return 0;

    if (s->csrCellLocalPathEnabled != 0)
    {
        if (launchResidentPoissonPoolPreselect(s, particleGrid, stream)) return 1;
        const int rc = launchCsrConditional(s, [&](cudaStream_t queue, const bool heavy)
        {
            if (heavy) return launchCsrSegmentedPoolReduction(s, dt, true, block, directory, queue);
            if (s->useSplitPreDirectory)
            {
                if (launchSplitPrePoissonPoolLightReduction(s, dt, block, poolSharedBytes, queue)) return 1;
            }
            else
            {
                accumulatePoissonPoolParticlesByCellKernel<false>
                    <<<s->nCells, block, poolSharedBytes, queue>>>(s->deviceState, dt);
                const cudaError_t error = cudaGetLastError();
                if (error != cudaSuccess)
                {
                    setLastError("accumulatePoissonPoolParticlesByCellKernel launch", error);
                    return 1;
                }
            }
            return launchPreparePoissonPoolSampling(s, grid, block, queue);
        });
        if (rc) return 1;
    }
    else
    {
        accumulateParticlePoolAtomicKernel<true>
            <<<particleGrid, s->particleBlockThreads, 0, stream>>>(s->deviceState, dt);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("accumulateParticlePoolAtomicKernel<true> launch", err);
            return 1;
        }
        reduceCollisionCellCentralKernel<true>
            <<<s->nCells, block, poolSharedBytes, stream>>>(s->deviceState, 0);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("selected pool central reduction", err);
            return 1;
        }
        if (launchPreparePoissonPoolSampling(s, grid, block, stream)) return 1;
    }

    if (beforeSampling(stream)) return 1;
    return launchPoissonPoolSampling(s, block, particleGrid, directory, stream);
}

#pragma once
#include "ParticleSplitDirectory.cuh"

int compactResidentParticles
(
    DeviceState* s,
    const int block,
    const int particleGrid,
    cudaStream_t stream
)
{
    if (s->csrCellLocalPathEnabled != 0)
    {
        if (publishDenseParticlePrefix(s, block, stream) != 0) return 1;
        if (s->nBoundarySources == 0 && prepareCsrHeavyBaseReductionTasks(s, block) != 0)
            return 1;
    }
    else
    {
        cudaError_t err = cudaSuccess;
#if GPU_OPERATOR_THERMAL
        err = cudaMemsetAsync(s->wallBoundParticleCountDevice, 0, sizeof(int), stream);
        if (err != cudaSuccess)
        {
            setLastError("reset wall-bound particle directory count", err);
            return 1;
        }
#endif
        const thrust::counting_iterator<int> particleIndices(0);
        const ActiveParticleIndexPredicate predicate{s->deviceState};
        err = cub::DeviceSelect::If
        (
            s->compactSelectTempStorage,
            s->compactSelectTempBytes,
            particleIndices,
            s->sortedParticleIndex,
            s->compactCountDevice,
            s->particleCapacity,
            predicate,
            stream
        );
        if (err != cudaSuccess)
        {
            setLastError("CUB DeviceSelect active particle indices", err);
            return 1;
        }
        gatherSelectedParticlesKernel<<<particleGrid, s->particleBlockThreads, 0, stream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("gatherSelectedParticlesKernel launch", err);
            return 1;
        }
        commitSelectedParticleBuffersKernel<<<1, 1, 0, stream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("commitSelectedParticleBuffersKernel launch", err);
            return 1;
        }
    }
    swapParticleBufferPointersHost(s);
    s->preBaseDirectoryReady = s->csrCellLocalPathEnabled != 0 ? 1 : 0;
    resetParticleSplitDirectory(*s);
    return 0;
}

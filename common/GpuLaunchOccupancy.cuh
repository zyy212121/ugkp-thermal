#pragma once

template<class Kernel>
int queryKernelBlocksPerSm
(
    int& blocksPerSm,
    const char* label,
    Kernel kernel,
    const int blockThreads,
    const size_t dynamicSharedBytes
)
{
    blocksPerSm = 0;
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor
    (
        &blocksPerSm,
        kernel,
        blockThreads,
        dynamicSharedBytes
    );
    if (err != cudaSuccess)
    {
        setLastError(label, err);
        return 1;
    }
    if (blocksPerSm <= 0)
    {
        std::snprintf(lastError, sizeof(lastError), "%s cannot launch with B=%d", label, blockThreads);
        return 1;
    }
    return 0;
}

int configureLaunchOccupancy(DeviceState* s)
{
    const int particleBlock = s->particleBlockThreads;
    const int block = s->reductionBlockThreads;
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err == cudaSuccess)
        err = cudaDeviceGetAttribute(&s->hardwareMaxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock, device);
    if (err == cudaSuccess)
        err = cudaDeviceGetAttribute(&s->hardwareMaxBlocksPerSm, cudaDevAttrMaxBlocksPerMultiprocessor, device);
    if (err != cudaSuccess)
    {
        setLastError("query UGKP hardware launch limits", err);
        return 1;
    }
    if (particleBlock > s->hardwareMaxThreadsPerBlock || block > s->hardwareMaxThreadsPerBlock)
    {
        setLastErrorText("B2 or B3 exceeds the device thread-block limit");
        return 1;
    }
    const int warpCount = (block + 31)/32;
    const size_t poolSharedBytes = 6u*static_cast<size_t>(warpCount)*sizeof(GpuReal);
    const size_t momentSharedBytes = 8u*static_cast<size_t>(warpCount)*sizeof(GpuEnergy);

    const auto checkFlux=[&](auto interior,auto general){
        int blocks=0;
        const int threads=s->fixedFaceBlockThreads;
        return queryKernelBlocksPerSm(blocks,"occupancy query gas face kernel",general,threads,0)
            || (!s->hostGasReconstruction && s->nInternalFaces>0
                && queryKernelBlocksPerSm(blocks,"occupancy query upwind interior kernel",interior,threads,0));
    };
    if(withGasFaceKernels<DeviceState>(s->hostTurbulenceModel,ugkwp::mixtureGasActive(*s),checkFlux))return 1;

    int pool = 0;
    int moments = 0;
    s->lightBlocksPerSm = 0;
    s->heavyBlocksPerSm = 0;
    s->csrHeavyWorkerGrid = 0;
    if (s->csrHeavyReductionEnabled != 0)
    {
        err = segmentedPoolBlocksPerSm(&pool, block, poolSharedBytes);
        if (err != cudaSuccess)
        {
            setLastError("occupancy query segmented pool worker kernels", err);
            return 1;
        }
        if (pool <= 0)
        {
            setLastErrorText("segmented pool worker kernels cannot launch with the selected B3");
            return 1;
        }
        if (queryKernelBlocksPerSm(moments, "occupancy query segmented moment worker kernel",
            accumulateCsrSegmentedMomentTasksPersistentKernel<postTransportFusePayload, !postTransportFusePayload>,
            block, momentSharedBytes) != 0)
            return 1;
        s->heavyBlocksPerSm = std::min(pool, moments);
        s->lightBlocksPerSm = s->heavyBlocksPerSm;
        s->csrHeavyWorkerGrid = s->multiprocessorCount*s->heavyBlocksPerSm;
    }
    else
    {
        err = lightPoolBlocksPerSm(&pool, block, poolSharedBytes);
        if (err != cudaSuccess)
        {
            setLastError("occupancy query light pool kernels", err);
            return 1;
        }
        if (pool <= 0)
        {
            setLastErrorText("light pool kernels cannot launch with the selected B3");
            return 1;
        }
        if (queryKernelBlocksPerSm(moments, "occupancy query light moment kernel",
            accumulateParticleMomentsSegmentedKernel<false, postTransportFusePayload>,
            block, momentSharedBytes) != 0)
            return 1;
        s->lightBlocksPerSm = std::min(pool, moments);
    }

    if (configureMobilePackingGrid(s) != 0) return 1;

    int survivors = 0;
    if (queryParticleKernelResidency(s, countParticlesByCellKernel<true>, s->particleBlocksPerSm) != 0) return 1;
    if (queryParticleKernelResidency(s, countParticlesByCellKernel<true, true>, survivors) != 0) return 1;
    s->particleBlocksPerSm = std::min(s->particleBlocksPerSm, survivors);
    setParticleWorkGridFromResidency(s, s->particleBlocksPerSm);
    if (configureTrackingWorkGrid(s) != 0) return 1;
#if GPU_OPERATOR_THERMAL
    if (configureAdditionalLaunchWorkGrids(s) != 0) return 1;
#endif

    std::fprintf
    (
        stderr,
        "Launch geometry: B1cell=%d B1face=%d (startup WorkPlan) "
        "B2=%d B3=%d SM=%d "
        "hardwareMaxThreadsPerBlock=%d hardwareMaxBlocksPerSM=%d "
        "particleBlocksPerSM=%d lightBlocksPerSM=%d "
        "heavyBlocksPerSM=%d\n",
        s->fixedCellBlockThreads,
        s->fixedFaceBlockThreads,
        s->particleBlockThreads,
        s->reductionBlockThreads,
        s->multiprocessorCount,
        s->hardwareMaxThreadsPerBlock,
        s->hardwareMaxBlocksPerSm,
        s->particleBlocksPerSm,
        s->lightBlocksPerSm,
        s->heavyBlocksPerSm
    );
    return syncDeviceState(s, "sync occupancy-derived launch geometry");
}

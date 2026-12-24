#pragma once
#include "../../../common/GpuCollisionStep.cuh"
#include "../../../common/GpuParticleCompaction.cuh"

extern "C" int ugkwpGpuResidentStrictAdvance
(
    void* handle,
    double dt,
    double simulationTime
)
{

    DeviceState* s = asState(handle);
    if (validateState(s, "advance") != 0)
    {
        return 1;
    }
    s->restartHistory.finishRestore();
    if(s->gasSpecies.mode!=ugkwp::GasMode::SingleLegacy
        && !(s->gasSpecies.mode==ugkwp::GasMode::MixtureFrozen && s->particlesMayBePresent)
    )
    {

        if(s->particlesMayBePresent)
        {setLastErrorText("selected mixture particle thermal and void-fraction coupling has no implementation");return 1;}
        return ugkwpGpuResidentStrictAdvanceGasOnly(handle,dt,simulationTime);
    }
    if (
        s->gasSpecies.mode==ugkwp::GasMode::SingleLegacy
        && publishStartupWorkPlan(s, dt, simulationTime-dt) != 0)
    {
        return 1;
    }

#ifndef UGKP_DEVELOPMENT_PROBES
    if (s->gasGraphMode < 0)
    {
        const char* value = std::getenv("UGKP_GAS_GRAPH");
        s->gasGraphMode = !value || std::strcmp(value, "1") == 0;
    }
    if (s->gasSpecies.mode == ugkwp::GasMode::SingleLegacy
        && s->gasGraphMode && !s->particlesMayBePresent && !s->hostGravityActive)
        return advancePureGasGraph(s, dt, simulationTime-dt);
#endif

    const int block = s->reductionBlockThreads;
    const int grid = (s->nCells + block - 1)/block;
    cudaError_t err = cudaSuccess;

#ifdef UGKP_DEVELOPMENT_PROBES
    DevelopmentAdvanceProbe developmentAdvanceProbe(s, dt, simulationTime);
    if (developmentAdvanceProbe.failed())
    {
        return 1;
    }
#define UGKP_DEV_PROBE_ENTER(STAGE) developmentAdvanceProbe.enter(STAGE)
#define UGKP_DEV_PROBE_LEAVE_IF(STAGE, EXECUTED) \
    do \
    { \
        if (developmentAdvanceProbe.leave(STAGE, EXECUTED) != 0) \
        { \
            return 1; \
        } \
    } while (false)
#define UGKP_DEV_PROBE_LEAVE(STAGE) \
    UGKP_DEV_PROBE_LEAVE_IF(STAGE, true)
#else
#define UGKP_DEV_PROBE_ENTER(STAGE) ((void)0)
#define UGKP_DEV_PROBE_LEAVE(STAGE) ((void)0)
#define UGKP_DEV_PROBE_LEAVE_IF(STAGE, EXECUTED) ((void)0)
#endif

    UGKP_DEV_PROBE_ENTER(ProbeGasFlux);
    if (advanceGasFluxScheduled(s, dt, simulationTime-dt) != 0)
    {
        return 1;
    }

    const int gasCellBlock = s->fixedCellBlockThreads;
    const int gasCellGrid = (s->nCells + gasCellBlock - 1)/gasCellBlock;
    if (applyGasGravitySource(s, gasCellGrid, gasCellBlock, dt) != 0)
    {
        return 1;
    }

    UGKP_DEV_PROBE_LEAVE(ProbeGasFlux);

    const bool skipParticlePath = !s->particlesMayBePresent || s->particleCapacity<=0;
    const bool pairedMixture=s->gasSpecies.mode==ugkwp::GasMode::MixtureFrozen && !skipParticlePath;

    auto submitParticles=[&](double dt,double simulationTime)->int {
    const auto stream=ugkp::gpu::particleRecordingStream(s);
    if (!skipParticlePath)
    {
    UGKP_DEV_PROBE_ENTER(ProbeEulerianCoupling);
    applyGasVolumeFractionSourceKernel<<<grid, block,0,stream>>>
    (
        s->deviceState,
        dt
    );
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("applyGasVolumeFractionSourceKernel launch", err);
        return 1;
    }
    recoverPrimitivesKernel<<<grid, block,0,stream>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("recoverPrimitivesKernel post-volume-source launch", err);
        return 1;
    }

    ParticleWallProfileLaunch wallProfile;
    if (prepareParticleGasExchange(s,grid,block,stream,wallProfile)) return 1;
    UGKP_DEV_PROBE_LEAVE(ProbeEulerianCoupling);

    UGKP_DEV_PROBE_ENTER(ProbeInjection);
    const bool runInjection = s->nBoundarySources > 0;
    if (runInjection)
    {
        err=preparePackingReception<false>(s,dt,stream);
        if (err!=cudaSuccess) {setLastError("packing inlet inventory",err); return 1;}
        launchBoundaryInjection(s,dt,simulationTime,stream,
            s->particlePhaseGraphs.positionSequence+1,s->particlePhaseGraphs.positionSequenceEnabled);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("injectBoundaryParticlesKernel launch", err);
            return 1;
        }
    }
    UGKP_DEV_PROBE_LEAVE_IF(ProbeInjection, runInjection);

    UGKP_DEV_PROBE_ENTER(ProbeBinPre);
    const int particleGrid = s->particleWorkGrid;
#ifdef UGKP_DEVELOPMENT_PROBES
    const bool runBinPre = s->csrCellLocalPathEnabled != 0;
#endif
    if (prepareParticleDirectoryAndSchedule(s, block) != 0)
    {
        return 1;
    }
    UGKP_DEV_PROBE_LEAVE_IF(ProbeBinPre, runBinPre);

    if (wallProfile.join(stream)) return 1;
    UGKP_DEV_PROBE_ENTER(ProbePressurePre);
    if
    (
        applyCollisionalPressureKick
        (
            s,
            0.5*dt,
            block,
            s->useSplitPreDirectory
        ) != 0
    )
    {
        return 1;
    }
    UGKP_DEV_PROBE_LEAVE(ProbePressurePre);

    UGKP_DEV_PROBE_ENTER(ProbeCollisionPool);
    recoverPrimitivesKernel<<<grid, block,0,stream>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("recoverPrimitivesKernel post-macro-coupling launch", err);
        return 1;
    }

    if(launchResidentCollisionPool(s,grid,block,particleGrid,dt,stream,
        [](cudaStream_t){return 0;}))return 1;

    if (particleGrid > 0)
    {
        correctPoissonThermalizedParticlesKernel<<<particleGrid, s->particleBlockThreads,0,stream>>>
        (
            s->deviceState,
            0
        );
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("correctPoissonThermalizedParticlesKernel launch", err);
            return 1;
        }
    }
    UGKP_DEV_PROBE_LEAVE(ProbeCollisionPool);

    UGKP_DEV_PROBE_ENTER(ProbeRelax);
    if (particleGrid>0 && launchParticleGasExchange(s,grid,block,particleGrid,stream,GpuTime(dt))) return 1;
    UGKP_DEV_PROBE_LEAVE(ProbeRelax);

    UGKP_DEV_PROBE_ENTER(ProbePressurePre);
    if (particleGrid > 0 && applyMobilePackingProjection(s, dt, block) != 0)
    {
        return 1;
    }
    UGKP_DEV_PROBE_LEAVE(ProbePressurePre);

    UGKP_DEV_PROBE_ENTER(ProbeTrack);
    if (particleGrid > 0)
    {
        err = launchParticleTracking(s, dt);
        if (err != cudaSuccess)
        {
            setLastError("trackParticlesLocalFaceWalkKernel launch", err);
            return 1;
        }
        err = settlePackingBed(s, ugkp::gpu::particleRecordingStream(s));
        if (err != cudaSuccess)
        {
            setLastError("packed-bed momentum settlement launch", err);
            return 1;
        }
    }
    UGKP_DEV_PROBE_LEAVE(ProbeTrack);

    UGKP_DEV_PROBE_ENTER(ProbeBinPost);
    const bool runBinPost =
        particleGrid > 0 && s->csrCellLocalPathEnabled != 0;
    if (runBinPost)
    {
        if (binParticlesByCell(s, block, true) != 0)
        {
            return 1;
        }
    }
    UGKP_DEV_PROBE_LEAVE_IF(ProbeBinPost, runBinPost);

    UGKP_DEV_PROBE_ENTER(ProbeMoments);
    if (launchPostTransportMomentPipeline(s, particleGrid, block) != 0)
    {
        return 1;
    }
    UGKP_DEV_PROBE_LEAVE(ProbeMoments);

    UGKP_DEV_PROBE_ENTER(ProbePressurePost);
    if (particleGrid > 0)
    {
        if (applyCollisionalPressureKick(s, 0.5*dt, block, 0,
            s->csrCellLocalPathEnabled != 0 && postTransportFusePayload) != 0)
        {
            return 1;
        }
    }
    UGKP_DEV_PROBE_LEAVE(ProbePressurePost);

    UGKP_DEV_PROBE_ENTER(ProbeCompaction);
    if (compactResidentParticles(s, block, particleGrid, stream) != 0) return 1;
    UGKP_DEV_PROBE_LEAVE(ProbeCompaction);

    }
    else
    {

        UGKP_DEV_PROBE_ENTER(ProbeEulerianCoupling);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeEulerianCoupling, false);
        UGKP_DEV_PROBE_ENTER(ProbeInjection);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeInjection, false);
        UGKP_DEV_PROBE_ENTER(ProbeBinPre);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeBinPre, false);
        UGKP_DEV_PROBE_ENTER(ProbePressurePre);
        UGKP_DEV_PROBE_LEAVE_IF(ProbePressurePre, false);
        UGKP_DEV_PROBE_ENTER(ProbeCollisionPool);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeCollisionPool, false);
        UGKP_DEV_PROBE_ENTER(ProbeRelax);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeRelax, false);
        UGKP_DEV_PROBE_ENTER(ProbeTrack);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeTrack, false);
        UGKP_DEV_PROBE_ENTER(ProbeBinPost);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeBinPost, false);
        UGKP_DEV_PROBE_ENTER(ProbeMoments);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeMoments, false);
        UGKP_DEV_PROBE_ENTER(ProbePressurePost);
        UGKP_DEV_PROBE_LEAVE_IF(ProbePressurePost, false);
        UGKP_DEV_PROBE_ENTER(ProbeCompaction);
        UGKP_DEV_PROBE_LEAVE_IF(ProbeCompaction, false);
    }

    return 0;
    };
#ifdef UGKP_DEVELOPMENT_PROBES
    if(submitParticles(dt,simulationTime))return 1;
#else
    if(!skipParticlePath&&ugkp::gpu::launchParticlePhaseGraph(s,dt,simulationTime,
        submitParticles,[&](){swapParticleBufferPointersHost(s);},
        [&](const char* label,cudaError_t error){setLastError(label,error);}))return 1;
#endif

    UGKP_DEV_PROBE_ENTER(ProbeBoundary);
    if (finaliseGasBoundaryStage(s, dt, simulationTime) != 0)
    {
        return 1;
    }

    UGKP_DEV_PROBE_LEAVE(ProbeBoundary);

#ifdef UGKP_DEVELOPMENT_PROBES
    if (developmentAdvanceProbe.finish(!skipParticlePath) != 0)
    {
        return 1;
    }
#endif

#undef UGKP_DEV_PROBE_ENTER
#undef UGKP_DEV_PROBE_LEAVE

    if(pairedMixture&&SharedGasTrialPolicy::complete(s))return 1;

    if(s->particlePhaseGraphs.positionSequenceEnabled
#ifndef UGKP_DEVELOPMENT_PROBES
        &&skipParticlePath
#endif
    )++s->particlePhaseGraphs.positionSequence;
    return 0;
}

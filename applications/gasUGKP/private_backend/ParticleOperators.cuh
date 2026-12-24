#pragma once
#include "operators/snapshotParticleGasCouplingStateKernel.cuh"

#include "operators/uniform01Device.cuh"

#include "operators/normalDevice.cuh"

#include "operators/solidPressureFromMomentsDevice.cuh"

#include "operators/computeCollisionalPressureKernel.cuh"

using PressureReal = GpuEnergy;
using PressureTime = GpuTime;
#include "GpuPressureKickAccumulation.cuh"
struct AnalyticPressureScratch
{
    __device__ static __forceinline__ void initialise(DeviceState&,int) {}
};

#include "GpuPressureLimiter.cuh"

#include "GpuPressureAnalyticPhysics.cuh"

#include "GpuPressureAnalyticLaunch.cuh"
#include "GpuPressurePipeline.cuh"
int applyCollisionalPressureKick(DeviceState* s,const double dt,const int block,
    const int split,const bool compact=false)
{
    return launchCommonPressureKick<AnalyticPressureLaunch>(s,dt,block,block,split!=0,compact);
}

constexpr GpuReal mobilePackingJacobiOmega = 0.8;

#define GPU_BLOCK_REDUCTION_PRUNED_TREE 1
#include "GpuBlockComponentReduction.cuh"
#undef GPU_BLOCK_REDUCTION_PRUNED_TREE

#include "operators/clearMobilePackingMomentsKernel.cuh"

#include "operators/pointInsideCell.cuh"
#include "operators/accumulateMobilePackingMomentsKernel.cuh"

#include "../../../common/gasNumerics/GpuPackingProjectionAlgebra.cuh"

#include "operators/prepareMobilePackingProjectionKernel.cuh"

#include "operators/mobilePackingParticleEligible.cuh"

#include "../../../common/gasNumerics/GpuPackingProjectionCooperative.cuh"

#include "../../../common/GpuMobilePackingHost.cuh"

#include "operators/granularCollisionTauFromCellDevice.cuh"

#include "GpuPackingReception.cuh"
#include "operators/injectBoundaryParticlesKernel.cuh"

#include "GpuParticleTransport.cuh"

#include "operators/trackParticlesLocalFaceWalkKernel.cuh"

#include "operators/particleGasExchange.cuh"
#include "GpuThermalParticleRelaxation.cuh"
#include "operators/relaxMobileParticlesToResidentGasKernelStatic.cuh"
#include "operators/particleGasExchangeLaunch.cuh"
#include "wall/ParticleNearWallGasLaunch.cuh"

#include "GpuCollisionProbability.cuh"

#define GPU_POOL_REPORT_PRETRANSPORT_COUNT 1
#include "operators/clearPoissonThermalPoolKernel.cuh"
#undef GPU_POOL_REPORT_PRETRANSPORT_COUNT

#define UGKP_PRESELECT_POISSON_POOL 1
#include "GpuCollisionPoolParticle.cuh"

#include "../../../common/GpuCollisionPoolCell.cuh"

#include "../../../common/GpuCollisionPoolSplitCell.cuh"

#include "../../../common/GpuCollisionPoolAtomic.cuh"

#include "GpuCollisionPoolRange.cuh"

#include "GpuCollisionPoolSplitParticle.cuh"

#include "operators/accumulateCsrSplitLogicalPoolTask.cuh"

#include "GpuCollisionPoolTarget.cuh"

#include "CsrPersistentQueue.cuh"

#include "GpuSegmentedPoolWorkers.cuh"
#include "../../../common/GpuPoissonPoolPreselect.cuh"
#undef UGKP_PRESELECT_POISSON_POOL

#include "operators/preparePoissonPoolSamplingKernel.cuh"

#include "../../../common/GpuCollisionPoolSampling.cuh"

#include "operators/samplePoissonPoolParticlesKernel.cuh"
#include "GpuPoissonSampleReduction.cuh"

#include "../../../common/GpuCollisionPoolCorrection.cuh"

__global__ void correctPoissonThermalizedParticlesKernel
(
    DeviceState* sp,
    const int applyThetaDrag
)
{
    DeviceState& s = *sp;
    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for
    (
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        i < nParticles;
        i += blockDim.x*gridDim.x
    )
    {
        correctOnePoissonThermalizedParticle(s, i, applyThetaDrag != 0);
    }
}

#include "GpuCellLocalPrimary.cuh"
#include "GpuParticlePayload.cuh"

#include "operators/gatherSelectedParticlesKernel.cuh"

#include "operators/swapParticlePointerDevice.cuh"

#include "GpuParticleBufferCommit.cuh"
#include "GpuDenseParticlePrefix.cuh"

#include "operators/clearParticleMomentsAndCountsAtomicKernel.cuh"

#include "operators/accumulateParticleMomentsAtomicKernel.cuh"

#include "operators/normalizeParticleMomentsAtomicKernel.cuh"

constexpr bool postTransportFusePayload = false;
#define GPU_MOMENT_REAL GpuEnergy
#define GPU_MOMENT_R(x) (x)
#define GPU_MOMENT_THERMAL 0
#define GPU_MOMENT_GATHER 1
#include "GpuParticleMoments.cuh"

#define GPU_PIPELINE_REAL GpuEnergy
#include "GpuSegmentedMomentWorkers.cuh"

int launchCsrSegmentedMomentReduction(DeviceState* s, const int block,
    const bool deferRecovery = false, const bool gatherSurvivors = false)
{
    return launchCommonSegmentedMomentReduction(s, block,
        {gatherSurvivors ? MomentPayload::gatherSurvivors : MomentPayload::momentsOnly,
         deferRecovery ? MomentRecovery::deferToAdvance : MomentRecovery::completeHere});
}

int launchCsrHeavyMomentReduction(DeviceState* s, const int block, const bool deferRecovery = false, const bool gatherSurvivors = false)
{
    return launchCsrSegmentedMomentReduction(s, block, deferRecovery, gatherSurvivors);

}

__global__ void solidRecoveryFromParticleMomentsKernel(DeviceState* sp);

#include "operators/clearParticleCellBinsKernel.cuh"

#include "operators/countParticlesByCellKernel.cuh"

#include "GpuInjectionDirectory.cuh"

__global__ void captureCompactedPreBaseOffsetsKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int stride = blockDim.x*gridDim.x;
    for
    (
        int c = blockIdx.x*blockDim.x + threadIdx.x;
        c <= s.nCells;
        c += stride
    )
    {
        s.preBaseCellOffset[c] = s.compactCellOffset[c];
    }
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        const int compactCount = clampRange
        (
            s.compactCellOffset[s.nCells],
            0,
            s.particleCapacity
        );
        *s.preBaseParticleCountDevice = compactCount;
        s.preBaseDirectoryReady = 1;
    }
}

#include "GpuHardwareReductionTile.cuh"

#include "GpuReductionTaskCount.cuh"

#include "GpuReductionTaskWrite.cuh"

#include "GpuReductionTaskMaterialize.cuh"

#include "GpuReductionTaskPipeline.cuh"

#include "../../../common/GpuParticleDirectoryHost.cuh"

int rebuildResidentParticleMomentsFromParticles
(
    DeviceState* s,
    const int nParticles
)
{
    const int block = s->reductionBlockThreads;
    const int warpCount = (block + 31)/32;
    const int grid = (s->nCells + block - 1)/block;
    cudaError_t err = cudaSuccess;

    if (s->csrCellLocalPathEnabled != 0)
    {
        clearParticleMomentsKernel<<<grid, block>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError
            (
                "clearParticleMomentsKernel restart/create recovery launch",
                err
            );
            return 1;
        }

        if (nParticles > 0 && s->particleCapacity > 0)
        {
            if (binParticlesByCell(s, block) != 0)
            {
                return 1;
            }

            const size_t momentSharedBytes =
                8u*static_cast<size_t>(warpCount)*sizeof(GpuEnergy);

            if (s->csrHeavyReductionEnabled != 0)
            {
                if (launchCsrHeavyMomentReduction(s, block) != 0)
                {
                    return 1;
                }
            }
            else
            {
                accumulateParticleMomentsSegmentedKernel<false>
                    <<<s->nCells, block, momentSharedBytes>>>
                    (s->deviceState);
                err = cudaGetLastError();
                if (err != cudaSuccess)
                {
                    setLastError
                    (
                        "accumulateParticleMomentsSegmentedKernel restart/create recovery launch",
                        err
                    );
                    return 1;
                }
            }
        }
    }
    else
    {
        const int countGrid = (s->nCells + 1 + block - 1)/block;
        clearParticleMomentsAndCountsAtomicKernel<<<countGrid, block>>>
        (
            s->deviceState
        );
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError
            (
                "clearParticleMomentsAndCountsAtomicKernel restart/create recovery launch",
                err
            );
            return 1;
        }

        if (nParticles > 0 && s->particleCapacity > 0)
        {
            accumulateParticleMomentsAtomicKernel<<<s->particleWorkGrid, s->particleBlockThreads>>>
            (
                s->deviceState
            );
            err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                setLastError
                (
                    "accumulateParticleMomentsAtomicKernel restart/create recovery launch",
                    err
                );
                return 1;
            }

            normalizeParticleMomentsAtomicKernel<<<grid, block>>>
            (
                s->deviceState
            );
            err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                setLastError
                (
                    "normalizeParticleMomentsAtomicKernel restart/create recovery launch",
                    err
                );
                return 1;
            }
        }
    }

    solidRecoveryFromParticleMomentsKernel<<<grid, block>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError
        (
            "solidRecoveryFromParticleMomentsKernel restart/create recovery launch",
            err
        );
        return 1;
    }

    if (s->restartHistory.initialiseFromParticles())
        initialiseEpsGPrevKernel<<<grid, block>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError
        (
            "initialiseEpsGPrevKernel restart/create recovery launch",
            err
        );
        return 1;
    }

    initialiseThetaDragAlphaKernel<<<grid, block>>>(s->deviceState);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError
        (
            "initialiseThetaDragAlphaKernel restart/create recovery launch",
            err
        );
        return 1;
    }

    return 0;
}

#include "GpuMechanicalRecovery.cuh"

#define GPU_PIPELINE_REAL GpuEnergy
#include "GpuMomentRecovery.cuh"
#define GPU_PIPELINE_REAL GpuEnergy
#include "GpuMomentPipeline.cuh"

#ifdef UGKP_DEVELOPMENT_PROBES

bool developmentProbeEnabled()
{
    return developmentProbe.mode != DevelopmentProbeMode::off;
}

bool developmentProbeFullValidation()
{
    return developmentProbe.mode == DevelopmentProbeMode::full;
}

void shutdownDevelopmentProbe()
{
    if (developmentProbe.deviceSummary != nullptr)
    {
        cudaFree(developmentProbe.deviceSummary);
        developmentProbe.deviceSummary = nullptr;
    }
    if (developmentProbe.totalStartEvent != nullptr)
    {
        cudaEventDestroy(developmentProbe.totalStartEvent);
        developmentProbe.totalStartEvent = nullptr;
    }
    if (developmentProbe.totalStopEvent != nullptr)
    {
        cudaEventDestroy(developmentProbe.totalStopEvent);
        developmentProbe.totalStopEvent = nullptr;
    }
    for (int stage = 0; stage < ProbeStageCount; ++stage)
    {
        developmentProbe.stageOccurrenceCount[stage] = 0;
        for (int occurrence = 0; occurrence < ProbeMaxOccurrences; ++occurrence)
        {
            if (developmentProbe.stageStartEvents[stage][occurrence] != nullptr)
            {
                cudaEventDestroy
                (
                    developmentProbe.stageStartEvents[stage][occurrence]
                );
                developmentProbe.stageStartEvents[stage][occurrence] = nullptr;
            }
            if (developmentProbe.stageStopEvents[stage][occurrence] != nullptr)
            {
                cudaEventDestroy
                (
                    developmentProbe.stageStopEvents[stage][occurrence]
                );
                developmentProbe.stageStopEvents[stage][occurrence] = nullptr;
            }
        }
    }
    if (developmentProbe.log != nullptr)
    {
        std::fflush(developmentProbe.log);
        std::fclose(developmentProbe.log);
        developmentProbe.log = nullptr;
    }

    developmentProbe.mode = DevelopmentProbeMode::off;
    developmentProbe.owner = nullptr;
    developmentProbe.interval = 1;
    developmentProbe.advanceIndex = 0;
    developmentProbe.failOnNonFinite = false;
    developmentProbe.pid = 0;
    developmentProbe.modeName = "off";
    developmentProbe.runId.clear();
    developmentProbe.variant.clear();
    developmentProbe.logPath.clear();
    developmentProbe.occupancy.clear();
    developmentProbe.injectedBySource.clear();
    developmentProbe.sourceResidualMass.clear();
}

void writeDevelopmentProbeCsvField(FILE* file, const char* value)
{
    std::fputc('"', file);
    if (value != nullptr)
    {
        for (const char* p = value; *p != '\0'; ++p)
        {
            if (*p == '"')
            {
                std::fputc('"', file);
                std::fputc('"', file);
            }
            else if (*p == '\n' || *p == '\r')
            {
                std::fputc(' ', file);
            }
            else
            {
                std::fputc(*p, file);
            }
        }
    }
    std::fputc('"', file);
}

int writeDevelopmentProbeHeader()
{
    static const char header[] =
        "schema_version,run_id,variant,backend_pid,step,simulation_time,dt,"
        "mode,timing_valid,status,error_stage,error_message,n_cells,"
        "block_exponent,block_threads,sm_count,particle_blocks_per_sm,"
        "light_blocks_per_sm,heavy_blocks_per_sm,heavy_reduction_enabled,"
        "particle_path,particle_count,particle_capacity,particle_utilisation,"
        "pretransport_particle_count,base_particle_count,"
        "injected_particle_count,removed_particle_count,injection_fraction,"
        "source_residual_mass,"
        "occupancy_sum,occupancy_nonempty,occupancy_min,occupancy_mean,"
        "occupancy_stddev,occupancy_cv,occupancy_p50,occupancy_p95,"
        "occupancy_p99,occupancy_max,occupancy_i2,occupancy_imax,"
        "heavy_threshold,heavy_tile_particles,heavy_cell_count,"
        "heavy_particle_count,heavy_cell_fraction,heavy_particle_fraction,"
        "heavy_task_count_estimate,occupancy_matches_count,bad_cells,"
        "bad_particles,bad_field_mask,first_bad_cell,first_bad_particle,"
        "total_ms,gas_flux_ms,eulerian_coupling_ms,injection_ms,bin_pre_ms,"
        "pressure_pre_ms,collision_pool_ms,relax_ms,track_ms,bin_post_ms,"
        "moments_ms,pressure_post_ms,compaction_ms,boundary_ms\n";

    if (std::fputs(header, developmentProbe.log) == EOF)
    {
        setLastErrorText("cannot write UGKP development probe CSV header");
        return 1;
    }
    if (std::fflush(developmentProbe.log) != 0)
    {
        setLastErrorText("cannot flush UGKP development probe CSV header");
        return 1;
    }
    return 0;
}

int writeDevelopmentProbeSample(const DevelopmentProbeSample& sample)
{
    FILE* const file = developmentProbe.log;
    if (file == nullptr)
    {
        setLastErrorText("UGKP development probe CSV is not open");
        return 1;
    }

    std::fprintf(file, "3,");
    writeDevelopmentProbeCsvField(file, developmentProbe.runId.c_str());
    std::fputc(',', file);
    writeDevelopmentProbeCsvField(file, developmentProbe.variant.c_str());
    std::fprintf
    (
        file,
        ",%d,%llu,%.17g,%.17g,",
        developmentProbe.pid,
        sample.step,
        sample.simulationTime,
        sample.dt
    );
    writeDevelopmentProbeCsvField(file, developmentProbe.modeName.c_str());
    std::fprintf(file, ",%d,", sample.timingValid);
    writeDevelopmentProbeCsvField(file, sample.status);
    std::fputc(',', file);
    writeDevelopmentProbeCsvField(file, sample.errorStage);
    std::fputc(',', file);
    writeDevelopmentProbeCsvField(file, sample.errorMessage);
    std::fprintf
    (
        file,
        ",%d,%d,%d,%d,%d,%d,%d,%d,"
        "%d,%d,%d,%.17g,%d,%d,%d,%d,%.17g,%.17g,"
        "%lld,%d,%d,%.17g,%.17g,%.17g,%d,%d,%d,%d,%.17g,%.17g,"
        "%d,%d,%d,%lld,%.17g,%.17g,%lld,%d,"
        "%llu,%llu,0x%016llx,%d,%d,%.9g",
        sample.nCells,
        sample.blockExponent,
        sample.blockThreads,
        sample.smCount,
        sample.particleBlocksPerSm,
        sample.lightBlocksPerSm,
        sample.heavyBlocksPerSm,
        sample.heavyReductionEnabled,
        sample.particlePath,
        sample.particleCount,
        sample.particleCapacity,
        sample.particleUtilisation,
        sample.preTransportParticleCount,
        sample.baseParticleCount,
        sample.injectedParticleCount,
        sample.removedParticleCount,
        sample.injectionFraction,
        sample.sourceResidualMass,
        sample.occupancySum,
        sample.occupancyNonEmpty,
        sample.occupancyMin,
        sample.occupancyMean,
        sample.occupancyStddev,
        sample.occupancyCv,
        sample.occupancyP50,
        sample.occupancyP95,
        sample.occupancyP99,
        sample.occupancyMax,
        sample.occupancyI2,
        sample.occupancyImax,
        sample.heavyThreshold,
        sample.heavyTileParticles,
        sample.heavyCellCount,
        sample.heavyParticleCount,
        sample.heavyCellFraction,
        sample.heavyParticleFraction,
        sample.heavyTaskCountEstimate,
        sample.occupancyMatchesCount,
        sample.badCells,
        sample.badParticles,
        sample.badFieldMask,
        sample.firstBadCell,
        sample.firstBadParticle,
        static_cast<double>(sample.totalMs)
    );
    for (int i = 0; i < ProbeStageCount; ++i)
    {
        std::fprintf(file, ",%.9g", static_cast<double>(sample.stageMs[i]));
    }
    std::fputc('\n', file);

    if (std::fflush(file) != 0 || std::ferror(file) != 0)
    {
        setLastErrorText("cannot write UGKP development probe CSV sample");
        return 1;
    }
    return 0;
}

std::string developmentProbePathForPid(const char* configured)
{
    std::string path(configured == nullptr ? "" : configured);
    const std::string token("%p");
    const std::string pidText = std::to_string(static_cast<long long>(::getpid()));
    std::string::size_type pos = 0;
    while ((pos = path.find(token, pos)) != std::string::npos)
    {
        path.replace(pos, token.size(), pidText);
        pos += pidText.size();
    }
    return path;
}

bool developmentProbeBoolean(const char* value)
{
    return
        value != nullptr
     &&
        (
            std::strcmp(value, "1") == 0
         || std::strcmp(value, "true") == 0
         || std::strcmp(value, "on") == 0
         || std::strcmp(value, "yes") == 0
        );
}

#include "../../../common/GpuDevelopmentProbeInit.cuh"

int collectDevelopmentProbeSample
(
    DeviceState* s,
    const bool particlePath,
    DevelopmentProbeSample& sample
)
{
    cudaError_t err = cudaEventSynchronize(developmentProbe.totalStopEvent);
    if (err != cudaSuccess)
    {
        setLastError("UGKP development probe final event synchronization", err);
        return 1;
    }

    float totalElapsedMs = 0.0f;
    err = cudaEventElapsedTime
    (
        &totalElapsedMs,
        developmentProbe.totalStartEvent,
        developmentProbe.totalStopEvent
    );
    if (err != cudaSuccess)
    {
        setLastError("cudaEventElapsedTime UGKP development probe total", err);
        return 1;
    }
    sample.totalMs = static_cast<double>(totalElapsedMs);
    for (int stage = 0; stage < ProbeStageCount; ++stage)
    {
        sample.stageMs[stage] = 0.0;
        for
        (
            int occurrence = 0;
            occurrence < developmentProbe.stageOccurrenceCount[stage];
            ++occurrence
        )
        {
            if
            (
                !developmentProbe.stageOccurrenceExecuted[stage][occurrence]
            )
            {
                continue;
            }
            float elapsedMs = 0.0f;
            err = cudaEventElapsedTime
            (
                &elapsedMs,
                developmentProbe.stageStartEvents[stage][occurrence],
                developmentProbe.stageStopEvents[stage][occurrence]
            );
            if (err != cudaSuccess)
            {
                setLastError
                (
                    "cudaEventElapsedTime UGKP development probe stage",
                    err
                );
                return 1;
            }
            sample.stageMs[stage] += static_cast<double>(elapsedMs);
        }
    }
    sample.timingValid = 1;

    int rawParticleCount = 0;
    err = cudaMemcpy
    (
        &rawParticleCount,
        s->particleCountDevice,
        sizeof(rawParticleCount),
        cudaMemcpyDeviceToHost
    );
    if (err != cudaSuccess)
    {
        setLastError("cudaMemcpy UGKP development probe particle count", err);
        return 1;
    }
    sample.particleCount = rawParticleCount;
    sample.particleUtilisation = s->particleCapacity > 0
      ? static_cast<double>(rawParticleCount)/static_cast<double>(s->particleCapacity)
      : 0.0;
    if (rawParticleCount < 0 || rawParticleCount > s->particleCapacity)
    {
        sample.badFieldMask |= ProbeBadParticleCount;
        ++sample.badParticles;
    }

    sample.preTransportParticleCount = rawParticleCount;
    if (particlePath && s->diagnosticPreTransportParticleCount != nullptr)
    {
        err = cudaMemcpy
        (
            &sample.preTransportParticleCount,
            s->diagnosticPreTransportParticleCount,
            sizeof(int),
            cudaMemcpyDeviceToHost
        );
        if (err != cudaSuccess)
        {
            setLastError
            (
                "cudaMemcpy diagnostic pre-transport particle count",
                err
            );
            return 1;
        }
    }

    if (s->nBoundarySources > 0)
    {
        try
        {
            developmentProbe.injectedBySource.resize
            (
                static_cast<size_t>(s->nBoundarySources)
            );
            developmentProbe.sourceResidualMass.resize
            (
                static_cast<size_t>(s->nBoundarySources)
            );
        }
        catch (...)
        {
            setLastErrorText
            (
                "cannot allocate development-probe injection mirrors"
            );
            return 1;
        }
        err = cudaMemcpy
        (
            developmentProbe.injectedBySource.data(),
            s->sourceInjectedCount,
            static_cast<size_t>(s->nBoundarySources)*sizeof(int),
            cudaMemcpyDeviceToHost
        );
        if (err == cudaSuccess)
        {
            err = cudaMemcpy
            (
                developmentProbe.sourceResidualMass.data(),
                s->sourceResidualMass,
                static_cast<size_t>(s->nBoundarySources)*sizeof(GpuReal),
                cudaMemcpyDeviceToHost
            );
        }
        if (err != cudaSuccess)
        {
            setLastError("cudaMemcpy development-probe injection counters", err);
            return 1;
        }
        for (const int count : developmentProbe.injectedBySource)
        {
            sample.injectedParticleCount += count;
        }
        for (const double residual : developmentProbe.sourceResidualMass)
        {
            sample.sourceResidualMass += residual;
        }
    }
    sample.baseParticleCount = std::max
    (
        sample.preTransportParticleCount - sample.injectedParticleCount,
        0
    );
    sample.removedParticleCount = std::max
    (
        sample.preTransportParticleCount - rawParticleCount,
        0
    );
    sample.injectionFraction = sample.preTransportParticleCount > 0
      ? static_cast<double>(sample.injectedParticleCount)
       /static_cast<double>(sample.preTransportParticleCount)
      : 0.0;

    if (particlePath)
    {
        err = cudaMemcpy
        (
            developmentProbe.occupancy.data(),
            s->cellParticleCount,
            static_cast<size_t>(s->nCells)*sizeof(int),
            cudaMemcpyDeviceToHost
        );
        if (err != cudaSuccess)
        {
            setLastError("cudaMemcpy UGKP development probe cell occupancy", err);
            return 1;
        }
    }
    else
    {
        std::fill
        (
            developmentProbe.occupancy.begin(),
            developmentProbe.occupancy.end(),
            0
        );
    }

    long double sumSquares = 0.0L;
    int occupancyMin = INT_MAX;
    int occupancyMax = INT_MIN;
    if (sample.heavyReductionEnabled != 0)
    {
        int dynamicPolicy[2] = {0, 0};
        err = cudaMemcpy
        (
            dynamicPolicy,
            reinterpret_cast<const unsigned char*>(s->deviceState)
              + offsetof(DeviceState, csrHeavyCellThreshold),
            sizeof(dynamicPolicy),
            cudaMemcpyDeviceToHost
        );
        if (err != cudaSuccess)
        {
            setLastError("copy dynamic UGKP heavy policy", err);
            return 1;
        }
        sample.heavyThreshold = dynamicPolicy[0];
        sample.heavyTileParticles = dynamicPolicy[1];
    }
    else
    {
        sample.heavyThreshold = 0;
        sample.heavyTileParticles = 0;
    }
    for (const int count : developmentProbe.occupancy)
    {
        sample.occupancySum += static_cast<long long>(count);
        sumSquares += static_cast<long double>(count)*count;
        occupancyMin = std::min(occupancyMin, count);
        occupancyMax = std::max(occupancyMax, count);
        sample.occupancyNonEmpty += count > 0 ? 1 : 0;
        if
        (
            sample.heavyReductionEnabled != 0
         && count > sample.heavyThreshold
        )
        {
            ++sample.heavyCellCount;
            sample.heavyParticleCount += static_cast<long long>(count);
            sample.heavyTaskCountEstimate +=
                (static_cast<long long>(count) + sample.heavyTileParticles - 1)
               /sample.heavyTileParticles;
        }
        if (count < 0)
        {
            sample.badFieldMask |= ProbeBadOccupancy;
        }
    }
    if (s->nCells > 0)
    {
        sample.occupancyMin = occupancyMin;
        sample.occupancyMax = occupancyMax;
        sample.occupancyMean =
            static_cast<double>(sample.occupancySum)/static_cast<double>(s->nCells);
        const long double mean = static_cast<long double>(sample.occupancyMean);
        long double variance = sumSquares/static_cast<long double>(s->nCells)
                             - mean*mean;
        variance = variance > 0.0L ? variance : 0.0L;
        sample.occupancyStddev = std::sqrt(static_cast<double>(variance));
        sample.occupancyCv = sample.occupancyMean > 0.0
          ? sample.occupancyStddev/sample.occupancyMean
          : 0.0;
        if (sample.occupancySum > 0)
        {
            const long double particleCount =
                static_cast<long double>(sample.occupancySum);
            sample.occupancyI2 = static_cast<double>
            (
                static_cast<long double>(s->nCells)*sumSquares
               /(particleCount*particleCount)
            );
            sample.occupancyImax =
                static_cast<double>(s->nCells)
               *static_cast<double>(occupancyMax)
               /static_cast<double>(sample.occupancySum);
            sample.heavyParticleFraction =
                static_cast<double>(sample.heavyParticleCount)
               /static_cast<double>(sample.occupancySum);
        }
        sample.heavyCellFraction =
            static_cast<double>(sample.heavyCellCount)
           /static_cast<double>(s->nCells);

        std::sort
        (
            developmentProbe.occupancy.begin(),
            developmentProbe.occupancy.end()
        );
        const size_t last = developmentProbe.occupancy.size() - 1;
        sample.occupancyP50 = developmentProbe.occupancy[(50u*last)/100u];
        sample.occupancyP95 = developmentProbe.occupancy[(95u*last)/100u];
        sample.occupancyP99 = developmentProbe.occupancy[(99u*last)/100u];
    }

    sample.occupancyMatchesCount =
        rawParticleCount >= 0
     && rawParticleCount <= s->particleCapacity
     && sample.occupancySum == static_cast<long long>(rawParticleCount);
    if (!sample.occupancyMatchesCount)
    {
        sample.badFieldMask |= ProbeBadOccupancy;
    }

    if (developmentProbeFullValidation())
    {
        err = cudaMemset
        (
            developmentProbe.deviceSummary,
            0,
            sizeof(DevelopmentProbeDeviceSummary)
        );
        if (err != cudaSuccess)
        {
            setLastError("cudaMemset UGKP development probe summary", err);
            return 1;
        }

        const int block = s->reductionBlockThreads;
        const int cellGrid = (s->nCells + block - 1)/block;
        validateDevelopmentProbeCellsKernel<<<cellGrid, block>>>
        (
            s->deviceState,
            developmentProbe.deviceSummary,
            particlePath ? 1 : 0
        );
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("validateDevelopmentProbeCellsKernel launch", err);
            return 1;
        }

        if (particlePath && s->particleWorkGrid > 0)
        {
            validateDevelopmentProbeParticlesKernel<<<s->particleWorkGrid, s->particleBlockThreads>>>
            (
                s->deviceState,
                developmentProbe.deviceSummary
            );
            err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                setLastError("validateDevelopmentProbeParticlesKernel launch", err);
                return 1;
            }
        }

        DevelopmentProbeDeviceSummary summary{};
        err = cudaMemcpy
        (
            &summary,
            developmentProbe.deviceSummary,
            sizeof(summary),
            cudaMemcpyDeviceToHost
        );
        if (err != cudaSuccess)
        {
            setLastError("cudaMemcpy UGKP development probe summary", err);
            return 1;
        }
        sample.badCells += summary.badCells;
        sample.badParticles += summary.badParticles;
        sample.badFieldMask |= summary.badFieldMask;
        sample.firstBadCell = summary.firstBadCellPlusOne == 0
          ? -1
          : summary.firstBadCellPlusOne - 1;
        sample.firstBadParticle = summary.firstBadParticlePlusOne == 0
          ? -1
          : summary.firstBadParticlePlusOne - 1;
    }

    if (sample.badFieldMask != 0)
    {
        sample.status = "state_invalid";
    }
    return 0;
}

constexpr bool developmentProbeIncludesScheduling = true;
#include "../../../common/GpuDevelopmentAdvanceProbe.cuh"

#endif

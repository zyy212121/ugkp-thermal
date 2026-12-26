#pragma once

inline int submitPackedParticleTransport
(
    DeviceState* s,
    GPU_OPERATOR_TIME dt,
    int block,
    int particleGrid
#ifdef UGKP_DEVELOPMENT_PROBES
    , DevelopmentAdvanceProbe* probe
#endif
)
{
#ifdef UGKP_DEVELOPMENT_PROBES
    if (probe) probe->enter(ProbePressurePre);
#endif
    if (particleGrid > 0 && applyMobilePackingProjection(s, dt, block) != 0)
        return 1;
#ifdef UGKP_DEVELOPMENT_PROBES
    if (probe && probe->leave(ProbePressurePre) != 0) return 1;
    if (probe) probe->enter(ProbeTrack);
#endif
    if (particleGrid > 0)
    {
        cudaError_t err = launchParticleTracking(s, dt);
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
#ifdef UGKP_DEVELOPMENT_PROBES
    if (probe && probe->leave(ProbeTrack) != 0) return 1;
#endif
    return 0;
}

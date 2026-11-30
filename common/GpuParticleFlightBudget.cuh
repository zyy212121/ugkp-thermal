#pragma once
#include "Diagnostics.H"

template<bool Preview>
__device__ bool continueParticleFlight
(
    DeviceState& s, int particle, int cell,
    GPU_OPERATOR_TIME remaining, GPU_OPERATOR_TIME batchStart
)
{
    // A finite batch bounds the no-progress search. With time consumed,
    // the same flight can resume at its last intersection.
    if (s.maxFaceWalkHops > 0 && remaining < batchStart) return true;
    if constexpr (!Preview)
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics, makeRecord(
            Code::TrajectoryStalled, 39601, 39, 0, EntityKind::Particle,
            particle, cell, remaining, batchStart));
    }
    return false;
}

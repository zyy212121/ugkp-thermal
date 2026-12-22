#pragma once

template<bool StuckPath>
__device__ void finalizeOneThermalizedParticlePath
(
    DeviceState& s,
    const int i,
    const GPU_OPERATOR_REAL candidateUx,
    const GPU_OPERATOR_REAL candidateUy,
    const GPU_OPERATOR_REAL candidateUz
)
{
    if (StuckPath)
    {
        finalizeOneThermalizedStuckParticle
        (
            s, i,
            candidateUx, candidateUy, candidateUz
        );
    }
    else
    {
        finalizeOneThermalizedMobileParticle
        (
            s, i,
            candidateUx, candidateUy, candidateUz
        );
    }
}

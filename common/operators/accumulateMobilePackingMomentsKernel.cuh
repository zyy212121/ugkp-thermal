#pragma once
#include "ParticleResidentInterval.H"

template<bool SommerfeldEnabled, bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&, int, GPU_OPERATOR_TIME);

__global__ void accumulateMobilePackingMomentsKernel(DeviceState* sp, const GPU_OPERATOR_TIME requestedDt)
{
    DeviceState& s = *sp;
    const auto dt = ugkwp::particleResidentStepDt(s, requestedDt);
    const int nParticles =
        clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for
    (
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        i < nParticles;
        i += blockDim.x*gridDim.x
    )
    {
        if (s.pStatus[i] != 1)
        {
            continue;
        }
        const int c = s.pCellId[i];
        if (c < 0 || c >= s.nCells)
        {
            continue;
        }
        const GPU_OPERATOR_REAL m = clampMin(finiteOr(s.pm[i], GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0));
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i] != 0)
        {
            if (s.reception.next) s.reception.next[i]=c;
            atomicAdd(&s.packingStuckRho[c], m);
            continue;
        }
#endif
        atomicAdd(&s.mobilePackingRho[c], m);
        atomicAdd(&s.packingCellCount[c], 1);
        const int destination = trackOneParticleLocalFaceWalk<false, true>(s, i, dt);
        if (s.reception.next) s.reception.next[i]=destination;
        if (destination >= 0)
        {
            atomicAdd(&s.mobilePackingPredictedMass[destination], m);
        }
    }
}

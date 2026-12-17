#pragma once
#include "ParticleResidentInterval.H"

template<bool SommerfeldEnabled = true>
__global__ void trackParticlesLocalFaceWalkKernel(DeviceState* sp, const GPU_OPERATOR_TIME requestedDt)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    DeviceState& s = *sp;
    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    const bool compact=splitPackingFlightPreview && s.jammingPressureEnabled
        && s.reception.pendingTracking>=0 && compactPackingFlights(s,true,dt);
    const int count=compact ? s.reception.pendingTracking : nParticles;
    for
    (
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        i < count;
        i += blockDim.x*gridDim.x
    )
    {
        const int slot=compact ? s.reception.crossings[1+i] : i;
        trackOneParticleLocalFaceWalk<SommerfeldEnabled>(s,compact && slot<0 ? ~slot : slot,dt);
    }
}

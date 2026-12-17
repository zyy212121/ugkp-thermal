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
        const int p=compact && slot<0 ? ~slot : slot;
        if (p<0 || p>=nParticles) continue;
        const bool tracked=s.csrCellLocalPathEnabled && s.pStatus[p]!=0;
        const int from=tracked ? s.pCellId[p] : -1;
        trackOneParticleLocalFaceWalk<SommerfeldEnabled>(s,p,dt);
        if (!tracked) continue;
        const int to=s.pStatus[p]==1 ? s.pCellId[p] : -1;
        if (to==from) continue;
        if (from>=0 && from<s.nCells) atomicSub(s.cellParticleCount+from,1);
        if (to>=0 && to<s.nCells) atomicAdd(s.cellParticleCount+to,1);
    }
}

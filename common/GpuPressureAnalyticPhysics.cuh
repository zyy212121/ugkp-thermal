#pragma once
#include "ParticleResidentInterval.H"

#include "GpuPressureUnsortedAlgebra.cuh"
#include "GpuPressureParticleUpdate.cuh"
template<bool CompactParticles = false>
__device__ inline void applyCollisionalPressureProjectionOneParticle
(
    DeviceState& s,
    const int i,
    const int c,
    const PressureReal ux0,
    const PressureReal uy0,
    const PressureReal uz0,
    const PressureReal ux1,
    const PressureReal uy1,
    const PressureReal uz1,
    const PressureReal theta1,
    const bool resolved,
    const PressureReal thermalScale,
    const PressureReal thetaScale
)
{
    if
    (
        i < 0
     || i >= s.particleCapacity
     || (CompactParticles ? s.compactPStatus : s.pStatus)[i] == 0
     || (CompactParticles ? s.compactPCellId : s.pCellId)[i] != c
    )
    {
        return;
    }
    updateMobilePressureParticle<CompactParticles>
        (s,i,ux0,uy0,uz0,ux1,uy1,uz1,theta1,thermalScale,thetaScale,resolved);
}

#include "GpuPreparePressureProjection.cuh"

#include "GpuPressureCellTraversal.cuh"
#include "GpuPressureAnalyticAdapter.cuh"
template<bool SplitDirectory, bool CompactParticles = false>
__global__ void applyAnalyticPressureProjectionKernel(DeviceState* sp,const PressureTime requestedDt)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    runCellPressureProjection<AnalyticPressureOperation,
        SplitDirectory?PressureDirectory::Split:PressureDirectory::Full,CompactParticles>(sp,dt);
}

template<bool SkipMarked = false>
__global__ void preparePressureProjectionCacheKernel
(DeviceState* sp, const PressureTime requestedKickDt, const int* marked = nullptr)
{
    const auto kickDt=ugkwp::particleResidentStepDt(*sp,requestedKickDt);
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c < s.nCells && (!SkipMarked || !marked[c]))
        s.pressureProjectionCache[c] = preparePressureProjectionCell(s, c, kickDt);
}

template<bool Compact=false>
__global__ void applyCachedPressureProjectionParticlesKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int nParticles = clampRange(Compact?s.cellParticleOffset[s.nCells]:*s.particleCountDevice, 0, s.particleCapacity);
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < nParticles; i += blockDim.x*gridDim.x)
    {
        if ((Compact?s.compactPStatus[i]:s.pStatus[i]) == 0) continue;
        const int c = Compact?s.compactPCellId[i]:s.pCellId[i];
        if (c < 0 || c >= s.nCells) continue;
        const PressureProjectionCell q = s.pressureProjectionCache[c];
        if (!q.active) continue;
        applyCollisionalPressureProjectionOneParticle<Compact>(s, i, c,
            q.ux0, q.uy0, q.uz0, q.ux1, q.uy1, q.uz1, q.theta1,
            q.resolved, q.thermalScale, q.thetaScale);
    }
}

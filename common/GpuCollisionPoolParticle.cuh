#pragma once
#include "GpuPoolSelection.cuh"




template<bool PoissonMode, bool LateThetaAndRng = PoissonMode>
__device__ __forceinline__ void accumulateOnePoolParticle
(
    DeviceState& s,
    const int c,
    const int i,
    const GPU_OPERATOR_REAL collisionProbability,
    GpuReal& mass,
    GpuReal& momX,
    GpuReal& momY,
    GpuReal& momZ,
    GpuReal& energy,
    GpuReal& count
)
{
    if (i < 0 || i >= s.particleCapacity) return;
#ifdef UGKP_PRESELECT_POISSON_POOL
    if constexpr (PoissonMode)
    {
        const auto mask=reinterpret_cast<const unsigned*>(ugkp::particleSlotScratch(s))[i/warpSize];
        if (!(mask&(1u<<(i%warpSize))) || s.pCellId[i]!=c) return;
    }
    else
#endif
    if (s.pStatus[i] == 0 || s.pCellId[i] != c) return;

    GPU_OPERATOR_REAL theta;
#if !GPU_POOL_THETA_AFTER_REJECTION
    if constexpr (!LateThetaAndRng)
    {
    theta = GPU_POOL_PARTICLE_THETA(s, i);
    if (!PoissonMode && theta <= GPU_OPERATOR_R(10.0)*s.thetaMin)
    {
        return;
    }

    }
#endif
#ifndef UGKP_PRESELECT_POISSON_POOL
    unsigned long long rng;
    if (PoissonMode)
    {
        if (!selectPoissonPoolParticle<LateThetaAndRng>(s, i, c, collisionProbability, rng))
        {
            return;
        }
    }
#endif



#if GPU_POOL_THETA_AFTER_REJECTION
    if constexpr (!LateThetaAndRng)
    {
        theta = GPU_POOL_PARTICLE_THETA(s, i);
        if (!PoissonMode && theta <= GPU_OPERATOR_R(10.0)*s.thetaMin)
        {
            return;
        }
    }

#endif
#define GPU_POOL_LOAD_LATE_THETA() if constexpr (LateThetaAndRng) theta = GPU_POOL_PARTICLE_THETA(s, i);
#include "GpuPoolParticleContribution.inl"
#undef GPU_POOL_LOAD_LATE_THETA
    const auto merged=mergeCollisionCentralMoments({mass,momX,momY,momZ,energy},
        particleCollisionCentralMoment(m,ux,uy,uz,theta));
    mass=merged.mass;momX=merged.ux;momY=merged.uy;momZ=merged.uz;energy=merged.q;
    count = collisionCountWord(collisionCountFromWord(count)+1);
#ifndef UGKP_PRESELECT_POISSON_POOL
    if constexpr (PoissonMode && LateThetaAndRng) s.pRng[i] = rng;
#endif
    s.pStatus[i] = 2;
}

#pragma once

__device__ __forceinline__ GpuReal coolVelocity(GpuReal u,GpuReal mean,GpuReal loss)
{
    return loss<GPU_R(0.5) ? u+loss*(mean-u) : mean+(GPU_R(1)-loss)*(u-mean);
}

__device__ __forceinline__ void coolCollisionParticle
(DeviceState& s,int i,int c,bool selected)
{
    const GpuReal loss=s.collisionStepRates[c].velocityLoss;
    if (!(loss>0)) return;
#if GPU_OPERATOR_THERMAL
    if (!selected && s.pStuck[i]) return;
#endif
    const auto& cell=s.collisionCellMoments[c];
    s.pux[i]=coolVelocity(s.pux[i],cell.ux,loss);
    s.puy[i]=coolVelocity(s.puy[i],cell.uy,loss);
    s.puz[i]=coolVelocity(s.puz[i],cell.uz,loss);
    const GpuReal theta=s.pTheta[i];
    const GpuReal keep=GPU_R(1)-loss;
    s.pTheta[i]=loss<GPU_R(0.5) ? theta-theta*(loss*(GPU_R(2)-loss)) : theta*(keep*keep);
}

template<bool DeferAcceptedRng>
__device__ __forceinline__ bool selectPoissonPoolParticle
(DeviceState& s,int i,int c,GpuReal probability,unsigned long long& rng)
{
    rng=s.pRng[i];
    const bool selected=uniform01Device(rng)<probability;
    coolCollisionParticle(s,i,c,selected);
    if (!DeferAcceptedRng || !selected) s.pRng[i]=rng;
    return selected;
}

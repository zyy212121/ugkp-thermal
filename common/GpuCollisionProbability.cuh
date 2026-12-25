#pragma once
#include "ParticleResidentInterval.H"
#include "operators/Relaxation.H"
__device__ __forceinline__ CollisionStepRates collisionRatesForCell
(DeviceState& s, const int c, const GPU_OPERATOR_TIME dt)
{
    const GpuReal tau=granularCollisionTauFromCellDevice(s,c);
    if (!(tau<GPU_R(0.5)*OfGreat && tau>OfSmall)) return {};
    const auto x=ugkwp::particleResidentStepDt(s,dt)/tau;
    const GpuReal p=clampRange(ugkwp::relaxationFraction(x),GPU_R(0),GPU_R(1));
    const GpuReal e=s.collisionalRestitution;
    const GpuReal loss=e<GPU_R(1) ? ugkwp::relaxationFraction(GPU_R(x)*((GPU_R(1)-e)*(GPU_R(1)+e)/GPU_R(3))) : GPU_R(0);
    return {p,loss};
}

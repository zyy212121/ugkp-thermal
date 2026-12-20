#pragma once
#include "ParticleResidentInterval.H"
__device__ __forceinline__ GPU_OPERATOR_REAL poissonCollisionProbabilityForCell
(DeviceState& s, const int c, const GPU_OPERATOR_TIME dt)
{
    const GPU_OPERATOR_TIME interval=ugkwp::particleResidentStepDt(s,dt);
    const GPU_OPERATOR_REAL tauColl = granularCollisionTauFromCellDevice(s, c);
    return (!(tauColl < GPU_OPERATOR_R(0.5)*OfGreat) || tauColl <= OfSmall)
      ? GPU_OPERATOR_R(0.0) : clampRange(GPU_OPERATOR_R(1.0) - exp(-interval/tauColl), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
}
__device__ __forceinline__ GPU_OPERATOR_REAL inelasticCollisionThetaFactor(const DeviceState& s, const int c)
{
    const GPU_OPERATOR_REAL e = clampRange(s.collisionalRestitution, GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    const GPU_OPERATOR_REAL k = (GPU_OPERATOR_R(1.0) - e*e)*GPU_OPERATOR_R(2.0)/GPU_OPERATOR_R(3.0);
    const GPU_OPERATOR_REAL p = clampRange(finiteOr(s.poissonCellCollisionProbability[c], GPU_OPERATOR_R(0.0)), GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
    if (!(k > GPU_OPERATOR_R(0.0)) || !(p > GPU_OPERATOR_R(0.0))) return GPU_OPERATOR_R(1.0);
    const GPU_OPERATOR_REAL logSurvival = p < GPU_OPERATOR_R(1.0) ? log1p(-p) : log(OfSmall);
    return clampRange(GPU_OPERATOR_R(1.0) + expm1(k*logSurvival)/p, GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
}

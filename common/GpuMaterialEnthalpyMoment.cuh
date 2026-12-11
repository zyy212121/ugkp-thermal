#pragma once
template<class Real>
__device__ __forceinline__ GpuReal materialEnthalpyMoment(const Real mass, const Real temperature)
{
    return GpuReal(mass)*GpuReal(particleSpecificEnthalpyDevice(temperature));
}


template<bool CompactParticles = false, class State, class Real>
__device__ __forceinline__ GpuReal materialEnthalpyMomentFromParticle
(const State& state, const int i, const Real mass, const Real temperature, long)
{
    const auto heat=materialEnthalpyMoment(mass,temperature);
    if constexpr(sizeof(GpuReal)==sizeof(float)){
        const auto* residual=CompactParticles?state.compactPThermalEnthalpyResidual:state.pThermalEnthalpyResidual;
        return heat+GpuReal(mass)*residual[i];
    }
    return heat;
}

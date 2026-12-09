#pragma once
template<class Real>
__device__ __forceinline__ GpuReal materialEnthalpyMoment(const Real mass, const Real temperature)
{
    return GpuReal(mass)*GpuReal(particleSpecificEnthalpyDevice(temperature));
}


template<bool CompactParticles = false, class State, class Real>
__device__ __forceinline__ GpuReal materialEnthalpyMomentFromParticle
(const State&, const int, const Real mass, const Real temperature, long)
{
    return materialEnthalpyMoment(mass, temperature);
}

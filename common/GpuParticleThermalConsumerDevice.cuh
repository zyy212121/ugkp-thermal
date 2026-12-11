#pragma once
#include "GpuParticleThermalConsumers.H"
#include <type_traits>

struct ParticleFiniteContactThermalCandidate
{
    bool valid;
    GpuReal particleTemperatureK;
    GpuReal wallEnergyJ;
    GpuReal remainder=0;
};

#ifdef GPU_PAIRED_PARTICLE_HEAT
template<class State, class Real>
__device__ __forceinline__ ParticleFiniteContactThermalCandidate particleFiniteContactThermalCandidateDevice
(const State& s, const int i, const Real wallTemperature, const Real physicalMass,
 const Real parcelMass, const Real conductanceIntegral)
{
    using Storage = typename std::decay<decltype(s.pT[i])>::type;
    ugkwp::ParticleThermalCarry<Storage> candidate
        {s.pT[i],readParticleHeatRemainder(s,i)};
    const auto publication = ugkwp::publishFiniteWallThermalHeat
    (
        candidate, GpuReal(wallTemperature), GpuReal(physicalMass), GpuReal(parcelMass),
        GpuReal(conductanceIntegral), Storage(s.TpMin), Storage(s.TpMax),
        particleCaloricDevice(s, i),s.particleFiniteContactMaximumIterations
    );
    return {publication.valid, GpuReal(candidate.temperature), publication.wallEnergy,candidate.specificEnthalpyResidual};
}

template<class State>
__device__ __forceinline__ void commitParticleFiniteContactThermalCandidateDevice
(State& s, const int i, const ParticleFiniteContactThermalCandidate& candidate)
{
    if(!candidate.valid)return;
    s.pT[i] = candidate.particleTemperatureK;
    storeParticleHeatRemainder(s,i,candidate.remainder);
}
#endif

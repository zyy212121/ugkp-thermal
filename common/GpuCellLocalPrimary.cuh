#pragma once
#include "GpuParticleFields.cuh"
#include "GpuParticleThermalCarryStorage.cuh"
#ifdef GPU_PARTICLE_EXTRA_FIELDS
using ParticleFieldExtension = GPU_PARTICLE_EXTRA_FIELDS;
#else
struct ParticleFieldExtension
{
    template<class State, class Pair>
    static __host__ __device__ __forceinline__ void forEachColumn(State&, Pair) {}
    template<class State>
    static constexpr bool relocatable() { return true; }
    template<class State>
    static __device__ __forceinline__ void remapPublished(State&, const int*, unsigned, unsigned) {}
    template<bool InPlace, class State>
    static __device__ __forceinline__ void publish(State&, int) {}
    template<class State>
    static __device__ __forceinline__ void clearPublished(State&) {}
};
#endif

template<bool InPlace = false>
__device__ __forceinline__ void copyCellLocalParticle
(DeviceState& s, const int i, const int c, const int dst)
{
#define GPU_COPY_SCALAR(src, dest, value) (InPlace ? s.src : s.dest)[dst] = value;
    GPU_PARTICLE_FIELDS_PRIMARY_BEFORE_CONTACT(GPU_COPY_SCALAR)
    copyParticleThermalEnthalpyResidual<InPlace>(s, i, dst, 0);
#ifdef GPU_PARTICLE_EXTRA_FIELDS
    GPU_PARTICLE_EXTRA_FIELDS::copyContactAge<InPlace>(s, i, dst);
#endif
    GPU_PARTICLE_FIELDS_PRIMARY_AFTER_CONTACT(GPU_COPY_SCALAR)
#ifdef GPU_PARTICLE_EXTRA_FIELDS
    GPU_PARTICLE_EXTRA_FIELDS::copy<InPlace>(s, i, dst);
#endif
    GPU_PARTICLE_FIELDS_IDENTITY(GPU_COPY_SCALAR)
    if (i!=dst) s.particleDynamics.invalidateEddySample(dst);
    if (s.particleDynamics.eddyClock)
        (InPlace ? s.particleDynamics.eddyClock : s.particleDynamics.compactEddyClock)[dst]=s.particleDynamics.eddyClock[i];
#undef GPU_COPY_SCALAR
#ifdef GPU_PARTICLE_EXTRA_FIELDS
    GPU_PARTICLE_EXTRA_FIELDS::publish<InPlace>(s, dst);
#endif
}

#ifdef GPU_PARTICLE_EXTRA_FIELDS
#undef GPU_PARTICLE_EXTRA_FIELDS
#endif

#pragma once
#include "GpuParticleFields.cuh"
#include "wall/GpuColdWall1DHandles.cuh"
#include "GpuParticleThermalCarryStorage.cuh"
#include "operators/swapParticlePointerDevice.cuh"
template<class Pair>
__host__ __device__ __forceinline__ void forEachParticleColumn(DeviceState& s, Pair pair)
{
#define GPU_PAIR_FIELD(src, dest, unused) pair(s.src, s.dest);
    GPU_PARTICLE_FIELDS_PRIMARY_BEFORE_CONTACT(GPU_PAIR_FIELD)
    if constexpr (sizeof(GpuReal)==sizeof(float)) pair(s.pThermalEnthalpyResidual, s.compactPThermalEnthalpyResidual);
    GPU_PARTICLE_FIELDS_PRIMARY_AFTER_CONTACT(GPU_PAIR_FIELD)
    ParticleFieldExtension::forEachColumn(s, pair);
    GPU_PARTICLE_FIELDS_IDENTITY(GPU_PAIR_FIELD)
    if (s.particleDynamics.eddyClock) pair(s.particleDynamics.eddyClock, s.particleDynamics.compactEddyClock);
#undef GPU_PAIR_FIELD
}
__host__ __device__ __forceinline__ void swapParticleBuffersDevice(DeviceState& s)
{
    forEachParticleColumn(s, [](auto*& active, auto*& scratch) { swapParticlePointerDevice(active, scratch); });
}



inline void swapParticleBufferPointersHost(DeviceState* s)
{
    if (s->csrCellLocalPathEnabled) swapParticleVelocityLevels(*s);
    else swapParticleBuffersDevice(*s);
}

template<class State>
__host__ __device__ auto publishParticleBaseDirectory(State& s,int ready,int)
    ->decltype(s.preBaseDirectoryReady=ready,void()){s.preBaseDirectoryReady=ready;}
template<class State>
__host__ __device__ void publishParticleBaseDirectory(State&,int,long){}
__global__ void commitCellLocalParticleBuffersKernel(DeviceState* sp)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }

    if(ugkp::diagnostics::hasFatal(sp->diagnostics))return;
    DeviceState& s = *sp;
    int compactCount = s.compactCellOffset[s.nCells];
    compactCount = compactCount < 0 ? 0 : compactCount;
    compactCount =
        compactCount > s.particleCapacity ? s.particleCapacity : compactCount;
    *s.particleCountDevice = compactCount;

    swapParticleBuffersDevice(s);
    publishParticleBaseDirectory(s,1,0);
}

__global__ void commitSelectedParticleBuffersKernel(DeviceState* sp)
{
    if (blockIdx.x != 0 || threadIdx.x != 0)
    {
        return;
    }

    if(ugkp::diagnostics::hasFatal(sp->diagnostics))return;
    DeviceState& s = *sp;
    const int compactCount =
        clampRange(*s.compactCountDevice, 0, s.particleCapacity);
    *s.particleCountDevice = compactCount;

    swapParticleBuffersDevice(s);
    publishParticleBaseDirectory(s,0,0);
}


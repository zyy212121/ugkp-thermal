#pragma once


#include "wall/ParticleColdProfileNodes.cuh"
template<bool CompactParticles=false>
__device__ __forceinline__ ugkwp::ParticleCaloric particleCaloricDevice(const DeviceState& s,int i)
{
 (void)s;(void)i;
 return {};
}
template<bool CompactParticles=false>
__device__ __forceinline__ GpuReal particleMaterialEnthalpyBaseDevice(const DeviceState& s,int i)
{
 const int count=particleColdProfileNodeCountDevice<CompactParticles>(s,i);
 if(!count){
  const auto h=particleCaloricDevice<CompactParticles>(s,i).enthalpy(GpuReal(CompactParticles?s.compactPT[i]:s.pT[i]));
  if constexpr(sizeof(GpuReal)==sizeof(float))
   return h+(CompactParticles?s.compactPThermalEnthalpyResidual[i]:s.pThermalEnthalpyResidual[i]);
  return h;
 }
 const GpuReal* h=s.pColdNodeSpecificEnthalpy+Foam::gpuWall::coldWallSlot(s,i,CompactParticles)*count;
 GpuReal mean=0.f;
 for(int n=0;n<count;++n)mean+=GpuReal(h[n])/GpuReal(count);
 return mean+Foam::gpuWall::coldProfileRemainder<GpuReal>(s,i,CompactParticles);
}
template<bool CompactParticles=false>
__device__ __forceinline__ GpuReal particleEffectiveSpecificEnthalpyDevice(const DeviceState& s,int i)
{return particleMaterialEnthalpyBaseDevice<CompactParticles>(s,i);}
template<bool CompactParticles=false>
__device__ __forceinline__ GpuReal particleEffectiveTemperatureDevice(const DeviceState& s,int i)
{
 if(!particleColdProfileNodeCountDevice<CompactParticles>(s,i))
  return CompactParticles?s.compactPT[i]:s.pT[i];
 return particleCaloricDevice<CompactParticles>(s,i).temperature(particleEffectiveSpecificEnthalpyDevice<CompactParticles>(s,i));
}

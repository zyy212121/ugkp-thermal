#pragma once


#include "wall/ParticleColdProfileNodes.cuh"
template<bool CompactParticles=false>
__device__ __forceinline__ ugkwp::ParticleCaloric particleCaloricDevice(const DeviceState& s,int i)
{
 ugkwp::ParticleCaloric law;
 if(particleColdProfileNodeCountDevice<CompactParticles>(s,i)){
  const auto& p=s.coldWallSolidificationParameters;
  law.phaseChange=true;law.meltingTemperature=GpuReal(p.meltingTemperatureK);
  law.mushyRange=GpuReal(p.mushyRangeK);law.latentHeat=GpuReal(p.latentHeatJkg);
  law.solidCp=GpuReal(p.solidSpecificHeatJkgK);
 }
 return law;
}
template<bool CompactParticles=false>
__device__ __forceinline__ GpuReal particleMaterialEnthalpyBaseDevice(const DeviceState& s,int i)
{
 const int count=particleColdProfileNodeCountDevice<CompactParticles>(s,i);
 if(!count)return particleCaloricDevice<CompactParticles>(s,i).enthalpy(GpuReal((CompactParticles?s.compactPT[i]:s.pT[i])));
 const int slot=(count==8?Foam::gpuWall::coldWallSlot(s,i,CompactParticles):i)*count;
 GpuReal mean=0.f;
 const auto accumulate=[&](const auto* h){for(int n=0;n<count;++n)mean+=GpuReal(h[slot+n])/GpuReal(count);};
 if(count==8)accumulate(s.pColdNodeSpecificEnthalpy);
 else accumulate(CompactParticles?s.compactPCold2DNodeSpecificEnthalpy:s.pCold2DNodeSpecificEnthalpy);
 return mean+(count==8?Foam::gpuWall::coldProfileRemainder<GpuReal>(s,i,CompactParticles):GpuReal(0));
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

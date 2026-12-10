#pragma once

__device__ __forceinline__ GpuReal pairedGasPhysicalVolume(const DeviceState&s,int c)
{return GpuReal(clampMin(s.epsGPrev[c],OfSmall))*GpuReal(s.V[c]);}
__device__ __forceinline__ GpuReal pairedGasEnergyFloor(const DeviceState&s,int c)
{
 const GpuReal rhoSafe=clampMin(finiteOr(s.rho[c],s.rhoMin),s.rhoMin);
 const bool repairDensity=!finiteDevice(s.rho[c]) || s.rho[c]<s.rhoMin;


 const GpuReal mx=repairDensity||!finiteDevice(s.rhoUx[c]/rhoSafe)?rhoSafe*finiteOr(s.rhoUx[c]/rhoSafe,GPU_R(0)):s.rhoUx[c];
 const GpuReal my=repairDensity||!finiteDevice(s.rhoUy[c]/rhoSafe)?rhoSafe*finiteOr(s.rhoUy[c]/rhoSafe,GPU_R(0)):s.rhoUy[c];
 const GpuReal mz=repairDensity||!finiteDevice(s.rhoUz[c]/rhoSafe)?rhoSafe*finiteOr(s.rhoUz[c]/rhoSafe,GPU_R(0)):s.rhoUz[c];
 const GpuReal rho=GpuReal(rhoSafe);
 const GpuReal kinetic=ugkwp::gasLegacyKineticEnergy(rho,
  ugkwp::gasEnergyFiniteOr(GpuReal(mx)/rho,GPU_R(0)),ugkwp::gasEnergyFiniteOr(GpuReal(my)/rho,GPU_R(0)),ugkwp::gasEnergyFiniteOr(GpuReal(mz)/rho,GPU_R(0)));
 const GpuReal legacy=ugkwp::gasLegacyMinimumInternalEnergy(GpuReal(s.rhoMin),rho,
  GpuReal(s.Rgas),GpuReal(s.TgasMin),GpuReal(s.gammaGas),GpuReal(OfSmall));
 return kinetic+ugkwp::particleGasMinimumInternalEnergy(s,c,legacy);
}

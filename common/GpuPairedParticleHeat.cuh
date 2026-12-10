#pragma once
#include "gasTransport/ParticleHeatReservoir.H"
#include "wall/ParticleSeenGas.cuh"
#include "operators/particleGasReservoir.cuh"



__device__ __forceinline__ bool pairedParticleHeatMember(const DeviceState& s,int i)
{
 if(!s.particleStuckModelConfigured)return false;
 return s.pStuck[i]!=Foam::gpuThermal::particleWallMobile || s.particleContactHeatEpoch[i];
}
struct PairedParticleHeatCandidate {GpuReal capacity, weightedCapacity, specificHeat;};
template<class Seen,bool SeenDrag,class State>
__device__ __forceinline__ PairedParticleHeatCandidate pairedParticleHeatCandidate
(const State& s,int i,GpuTime dt)
{
 if(!(dt>0.f)||s.pStatus[i]==0||!(s.pm[i]>0)||!pairedParticleHeatMember(s,i))return {0.f,0.f,0.f};
 const int c=s.pCellId[i];if(c<0||c>=s.nCells)return {0.f,0.f,0.f};
 const auto law=particleCaloricDevice(s,i);
 const GpuReal base=particleMaterialEnthalpyBaseDevice(s,i);
 const GpuReal oldH=base,Ti=particleEffectiveTemperatureDevice(s,i);
 GpuReal cp=law.specificHeat(Ti);
 if(!(cp>0.f)||!ugkwp::finiteThermalCarry(oldH)||!ugkwp::finiteThermalCarry(Ti))return {0.f,0.f,0.f};
 const bool stuck=s.pStuck[i]!=Foam::gpuThermal::particleWallMobile;
 const GpuReal ux=stuck?0.f:GpuReal(s.pux[i]),uy=stuck?0.f:GpuReal(s.puy[i]),uz=stuck?0.f:GpuReal(s.puz[i]);
 const ParticleSeenGas cell{GpuReal(clampMin(s.couplingTgasOld[c],s.TgasMin)),
  GpuReal(s.couplingUxOld[c]),GpuReal(s.couplingUyOld[c]),GpuReal(s.couplingUzOld[c])};
 const ParticleSeenGas gas=Seen::template seen<SeenDrag>(s,i,c,cell);
 const GpuReal dx=gas.ux-ux,dy=gas.uy-uy,dz=gas.uz-uz;
 const GpuReal d=GpuReal(clampMin(finiteOr(s.pd[i],s.particleDiameterFallback),GPU_R(1e-12f)));
 const GpuReal re=GpuReal(clampMin(s.couplingRhoOld[c],s.rhoMin))*d*std::sqrt(dx*dx+dy*dy+dz*dz)/GpuReal(clampMin(s.couplingGasViscosity[c],GPU_R(1e-30f)));
 const GpuReal nu=2.f+GPU_R(0.6)*std::sqrt(re>0.f?re:0.f)*GpuReal(s.couplingGasPrandtlOneThird[c]);
 const GpuReal Tg=clampMin(gas.T,GpuReal(s.TgasMin));
 const GpuReal conductivity=Tg==cell.T?GpuReal(s.couplingGasConductivity[c]):GpuReal(molecularGasConductivity(s,c,Tg));
 const GpuReal conductancePerMass=6.f*nu*conductivity/(GpuReal(s.rhoSolid)*d*d);
 const int count=particleColdProfileNodeCountDevice(s,i);
 const GpuReal equilibriumIncrement=count==8 ? law.enthalpyIncrement(Ti,Tg-Ti) : 0.f;
 if(count==8 && Tg!=Ti){
  const GpuReal secant=equilibriumIncrement/(Tg-Ti);
  if(secant>0.f)cp=secant;
 }
 const GpuReal rate=conductancePerMass/cp;
 const GpuReal a=-std::expm1(-(rate>0.f?rate:0.f)*GpuReal(dt));
 if(count==64){





  const GpuReal upper=conductancePerMass*GpuReal(dt)*(Tg>0.f?Tg:0.f);
  return {GpuReal(s.pm[i])*cp,GpuReal(s.pm[i])*cp*a,upper};
 }
 GpuReal deltaT=a*(Tg-Ti);
 const GpuReal lowerT=GpuReal(s.TpMin)-Ti;
 const GpuReal upperT=GpuReal(s.TpMax)-Ti;
 const GpuReal lower=lowerT<0.f?lowerT:0.f;
 const GpuReal upper=upperT>0.f?upperT:0.f;
 if(deltaT<lower)deltaT=lower;
 if(deltaT>upper)deltaT=upper;

 GpuReal dh=law.enthalpyIncrement(Ti,deltaT);


 GpuReal effectiveA=a;
 if(Tg!=Ti)effectiveA=deltaT/(Tg-Ti);
 if(deltaT!=0.f)cp=dh/deltaT;
 if(count==8){
  dh=equilibriumIncrement*a;
  effectiveA=a;
  if(Tg!=Ti)cp=equilibriumIncrement/(Tg-Ti);
  const GpuReal lower=ugkwp::coldWallUniformCoolingBound
      (s.pColdNodeSpecificEnthalpy+Foam::gpuWall::coldWallSlot(s,i)*8,8,Foam::gpuWall::coldProfileRemainder<GpuReal>(s,i));
  if(dh<lower){dh=lower;if(equilibriumIncrement!=0.f)effectiveA=dh/equilibriumIncrement;}
 }
 const GpuReal capacity=GpuReal(s.pm[i])*cp;
 return {capacity,capacity*effectiveA,dh};
}

__device__ __forceinline__ void clearPairedParticleHeatCell(DeviceState& s,int c)
{
 if(s.particleHeatCoefficient==nullptr||s.particleHeatBudget==nullptr)return;
 s.particleHeatCoefficient[c]=0.f;s.particleHeatBudget[c]=0.f;s.rhoENext[c]=0.f;
}


template<class Seen=ParticleCellMeanGas,bool SeenDrag=false>
__device__ __forceinline__ void accumulatePairedParticleHeatCandidate
(DeviceState& s,int i,GpuTime dt)
{
 if(s.particleHeatCoefficient==nullptr||s.particleHeatBudget==nullptr)return;

  s.particleContactHeatEpoch[i]=pairedParticleHeatMember(s,i);
 const auto p=pairedParticleHeatCandidate<Seen,SeenDrag>(s,i,dt);
 s.particleContactHeatCandidate[i]=p.capacity>0.f?p.specificHeat:0.f;
 if(!(p.capacity>0.f))return;
 const int c=s.pCellId[i];atomicAdd(s.particleHeatCoefficient+c,p.weightedCapacity);
 if(p.specificHeat>0) atomicAdd(s.particleHeatBudget+c,GpuReal(s.pm[i])*p.specificHeat);
 atomicAdd(s.rhoENext+c,p.capacity);
}
__global__ void acceptPairedParticleHeatKernel(DeviceState*sp)
{
 DeviceState&s=*sp;int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=s.nCells)return;
 const GpuReal C=s.rhoENext[c],A=s.particleHeatCoefficient[c],Q=s.particleHeatBudget[c];
 const GpuReal volume=pairedGasPhysicalVolume(s,c);
 GpuReal Cg=volume*GpuReal(clampMin(finiteOr(s.rho[c],s.rhoMin),s.rhoMin))*GpuReal(s.Rgas)
  /ugkwp::gasLegacyCaloricDenominator(GpuReal(s.gammaGas),GpuReal(OfSmall));


 Cg=ugkwp::particleGasHeatCapacity(s,c,volume,Cg);
 GpuReal scale=C>0.f?ugkwp::pairedHeatBathFraction(A/C,C,Cg):0.f;
 const GpuReal available=(s.rhoE[c]-pairedGasEnergyFloor(s,c))*volume;
 scale*=ugkwp::pairedHeatAcceptanceScale(scale*Q,available);
 s.particleExchangeEnergy[c]=scale*Q;
 s.particleHeatCoefficient[c]=scale;s.particleHeatBudget[c]=0.f;
}
__device__ __forceinline__ void publishPairedParticleGasHeat(DeviceState&s,int i,GpuTime dt)
{
 if(s.particleHeatCoefficient==nullptr||s.particleHeatBudget==nullptr)return;
 if(!pairedParticleHeatMember(s,i) || particleColdProfileNodeCountDevice(s,i)==64)return;
 const int c=s.pCellId[i];const GpuReal dh=s.particleHeatCoefficient[c]*s.particleContactHeatCandidate[i];
 if(dh==0.f)return;
 GpuReal accepted=0.f;const int count=particleColdProfileNodeCountDevice(s,i);
 if(count){
  const auto publish=[&](auto* nodes){return ugkwp::publishColdWallUniformSpecificHeat(nodes,count,dh);};
  const auto result=count==8
      ?publish(s.pColdNodeSpecificEnthalpy+Foam::gpuWall::coldWallSlot(s,i)*count)
      :publish(s.pCold2DNodeSpecificEnthalpy+i*count);
  if(!result.valid)return;
  accepted=result.acceptedSpecificHeat;
  s.pT[i]=GpuReal(particleEffectiveTemperatureDevice(s,i));
 }else{
  ugkwp::ParticleThermalCarry<GpuReal> state{s.pT[i]};
  const auto result=ugkwp::publishParticleThermalHeat(state,dh,s.TpMin,s.TpMax,particleCaloricDevice(s,i));
  if(!result.valid)return;
  s.pT[i]=state.temperature;
  accepted=result.acceptedSpecificHeat;
 }
 atomicAdd(s.particleHeatBudget+c,GpuReal(s.pm[i])*accepted);
}
__global__ void settlePairedParticleHeatKernel(DeviceState*sp)
{
 DeviceState&s=*sp;int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=s.nCells)return;
 const GpuReal q=s.particleHeatBudget[c];if(q==0.f)return;

 s.rhoE[c]-=q/pairedGasPhysicalVolume(s,c);
 recoverGasPrimitiveCell(s,c);
}

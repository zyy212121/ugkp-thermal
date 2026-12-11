#pragma once
#include "GpuParticleCaloric.H"
#include "GpuColdWallSolidification.H"
#include <cfloat>
#include <cmath>
#if defined(__CUDACC__)
#define UGKWP_COLD_CARRY_HD __host__ __device__
#else
#define UGKWP_COLD_CARRY_HD
#endif
namespace ugkwp {
struct ColdWallHeatPublication { bool valid; GpuReal acceptedSpecificHeat; };
template<class Node>
UGKWP_COLD_CARRY_HD inline GpuReal coldWallUniformCoolingBound(const Node* nodes,int count,GpuReal fixedOffset=0) {
 GpuReal minimum=nodes[0];
 for(int j=1;j<count;++j)if(nodes[j]<minimum)minimum=nodes[j];
 minimum+=fixedOffset;
 return minimum>0.0f?-minimum:0.0f;
}
template<class Node>
UGKWP_COLD_CARRY_HD inline ColdWallHeatPublication publishColdWallUniformSpecificHeat
(Node* nodes,int count,GpuReal specificHeat,GpuReal* remainder=nullptr) {
 if(!nodes||count<=0||!(std::fabs(specificHeat)<=GPU_REAL_MAX))return {false,0.0f};
 GpuReal accepted=0.0f;
 const GpuReal prior=remainder?*remainder:GpuReal(0);
 const GpuReal increment=specificHeat+prior;
 for(int j=0;j<count;++j){
  const GpuReal target=nodes[j]+increment;
  if(!(std::fabs(GpuReal(nodes[j]))<=GPU_REAL_MAX)||!(std::fabs(target)<=GPU_REAL_MAX))return {false,0.0f};
  accepted+=(target-nodes[j])/GpuReal(count);
 }
 for(int j=0;j<count;++j)nodes[j]+=increment;
 if(remainder){
  const GpuReal next=std::fabs(specificHeat)>=std::fabs(prior)
      ? (specificHeat-accepted)+prior:(prior-accepted)+specificHeat;
  *remainder=next;
  accepted+=next-prior;
 }
 return {true,accepted};
}
UGKWP_COLD_CARRY_HD inline ParticleCaloric coldWallCarryCaloric
(const Foam::gpuThermal::ColdWallSolidificationParameters& p) {
 return Foam::gpuThermal::coldWallCaloric(p);
}
template<class Parameters>
UGKWP_COLD_CARRY_HD inline GpuReal coldWallCarrySolidFraction(GpuReal temperature,const Parameters& p) {
 const GpuReal tl=GpuReal(p.meltingTemperatureK)+0.5f*GpuReal(p.mushyRangeK);
 const GpuReal f=(tl-temperature)/GpuReal(p.mushyRangeK);return f<0.0f?0.0f:(f>1.0f?1.0f:f);
}
}
using ColdWallThermalReal=GpuReal;
UGKWP_COLD_CARRY_HD inline ColdWallThermalReal coldWallCarryTemperature
(ColdWallThermalReal h,const Foam::gpuThermal::ColdWallSolidificationParameters& p) {
#ifdef GPU_PAIRED_PARTICLE_HEAT
 return ugkwp::coldWallCarryCaloric(p).temperature(h);
#else
 return Foam::gpuThermal::coldWallTemperatureFromSpecificEnthalpyK(h,p);
#endif
}
UGKWP_COLD_CARRY_HD inline ColdWallThermalReal coldWallCarrySpecificHeat
(ColdWallThermalReal t,const Foam::gpuThermal::ColdWallSolidificationParameters& p) {
#ifdef GPU_PAIRED_PARTICLE_HEAT
 return ugkwp::coldWallCarryCaloric(p).specificHeat(t);
#else
 return Foam::gpuThermal::coldWallApparentSpecificHeat(t,p);
#endif
}
UGKWP_COLD_CARRY_HD inline ColdWallThermalReal coldWallCarryFraction
(ColdWallThermalReal t,const Foam::gpuThermal::ColdWallSolidificationParameters& p) {
 return ugkwp::coldWallCarrySolidFraction(t,p);
}
#undef UGKWP_COLD_CARRY_HD

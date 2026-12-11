#pragma once
#include <cmath>
#include <stdexcept>
#include "GpuParticleCaloric.H"
namespace ugkwp { namespace particleRestart {


inline GpuReal importMobileTemperature(double temperature,double carry) {
 const GpuReal t=static_cast<GpuReal>(temperature);
 if constexpr(sizeof(GpuReal)==sizeof(float))return t;
 if(carry==0)return t;
 const ugkwp::ParticleCaloric material;
 return material.temperature(material.enthalpy(t)+GpuReal(carry));
}
template<class Node>
inline void importProfile(const Node* oldNodes,Node* nodes,int count,double carry) {
 for(int n=0;n<count;++n)nodes[n]=static_cast<Node>(double(oldNodes[n])+carry);
}
template<class Snapshot>
inline void importParticleThermalHistory(Snapshot& p,double originalTemperature,
 double carry,const ugkwp::ParticleCaloric* contactLaw=nullptr) {
 if(!std::isfinite(carry)||!std::isfinite(GpuReal(carry)))throw std::runtime_error("non-finite particle heat remainder");
 if(!contactLaw){
  p.thermal.temperature=importMobileTemperature(originalTemperature,carry);
  if constexpr(sizeof(GpuReal)==sizeof(float))p.thermal.specificEnthalpyResidual=GpuReal(carry);
  return;
 }
 auto& nodes=p.thermal.coldNodeSpecificEnthalpy;
 constexpr int count=sizeof(nodes)/sizeof(nodes[0]);
 importProfile(nodes,nodes,count,carry);
 GpuReal mean=0;
 for(int n=0;n<count;++n)mean+=nodes[n]/GpuReal(count);
 p.thermal.temperature=contactLaw->temperature(mean+p.thermal.coldProfileRemainder);
}
}}

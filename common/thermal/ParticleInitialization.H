#pragma once
#include "ParticleState.H"
#include "ParticlePhaseConfiguration.H"
#include "../GpuParticleCaloric.H"
#include <cmath>
namespace ugkp { namespace thermal {


template<class Vector,class PhysicalVector>
GpuReal particleSnapshotThermalEnergy(const ParticleState<Vector,PhysicalVector>& p,int contactModel) {
    GpuReal h=ugkwp::ParticleCaloric{}.enthalpy(p.thermal.temperature);
    if(p.state&&contactModel==3){h=p.thermal.coldProfileRemainder;for(GpuReal value:p.thermal.coldNodeSpecificEnthalpy)h+=GpuReal(value)/8;}
    return p.mass*((h+p.thermal.specificEnthalpyResidual)+p.thermal.coldEnthalpyDatum);
}


template<class Vector,class PhysicalVector>
bool initializeMobileParticleHistory(ParticleState<Vector,PhysicalVector>& p,const ParticlePhaseConfiguration& config) {
    if(p.thermal.initialized)return true;
    if(p.state!=0||!std::isfinite(p.mass)||!(p.mass>0)||!std::isfinite(p.energy))return false;
    const ugkwp::ParticleCaloric law;
    const GpuReal h=p.energy/p.mass,T=law.temperature(h);
    if(!std::isfinite(T)||T<config.minimumTemperature||T>config.maximumTemperature)return false;
    p.thermal.temperature=T;
    if constexpr(sizeof(GpuReal)==sizeof(float))p.thermal.specificEnthalpyResidual=h-law.enthalpy(T);
    p.thermal.savedVelocity[0]=p.velocity.x;p.thermal.savedVelocity[1]=p.velocity.y;p.thermal.savedVelocity[2]=p.velocity.z;
    p.thermal.initialized=true;return true;
}
}}

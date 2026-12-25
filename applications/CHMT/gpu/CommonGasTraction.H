#ifndef CHMT_GPU_COMMONGASTRACTION_H
#define CHMT_GPU_COMMONGASTRACTION_H
#include "core/Types.H"
#include "../../../common/gasNumerics/OpenFoamViscousFlux.cuh"
namespace chmt {
CHMT_HD inline GasGradient surfaceVelocityGradient(const GasGradient& input,PhysicalVec3 bulk,PhysicalVec3 trace,PhysicalVec3 normal,EnergyReal distance) {
    GasGradient result=input;
    const EnergyReal difference[3]={EnergyReal(bulk.x)-EnergyReal(trace.x),EnergyReal(bulk.y)-EnergyReal(trace.y),EnergyReal(bulk.z)-EnergyReal(trace.z)};
    for(int d=0;d<3;++d){
        const EnergyReal correction=difference[d]/distance-dot(input.velocity[d],normal);
        result.velocity[d]={EnergyReal(input.velocity[d].x)+EnergyReal(normal.x)*correction,
            EnergyReal(input.velocity[d].y)+EnergyReal(normal.y)*correction,
            EnergyReal(input.velocity[d].z)+EnergyReal(normal.z)*correction};
    }
    return result;
}
CHMT_HD inline PhysicalVec3 viscousTraction(const GasGradient& gradient,PhysicalVec3 area,
    PhysicalReal viscosity,PhysicalReal turbulentPressure=0) {
    using V=ugkptransport::Vector3;
    const V a{area.x,area.y,area.z};
    const V gx{gradient.velocity[0].x,gradient.velocity[0].y,gradient.velocity[0].z};
    const V gy{gradient.velocity[1].x,gradient.velocity[1].y,gradient.velocity[1].z};
    const V gz{gradient.velocity[2].x,gradient.velocity[2].y,gradient.velocity[2].z};
    const V normalGradient{dot(gradient.velocity[0],area),dot(gradient.velocity[1],area),dot(gradient.velocity[2],area)};
    const auto traction=ugkptransport::openFoamNewtonianTraction(viscosity,a,normalGradient,gx,gy,gz);
    const PhysicalVec3 result{traction.x,traction.y,traction.z};
    return turbulentPressure==0?result:result-area*turbulentPressure;
}
}
#endif

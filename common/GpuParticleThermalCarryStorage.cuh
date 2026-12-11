#pragma once
#include "GpuPrecisionTypes.H"

template<class State>
__device__ __forceinline__ GpuReal readParticleHeatRemainder(const State& s,int i){
    if constexpr(sizeof(GpuReal)==sizeof(float))return s.pThermalEnthalpyResidual[i];
    return GpuReal(0);
}
template<class State>
__device__ __forceinline__ void storeParticleHeatRemainder(State& s,int i,GpuReal value){
    if constexpr(sizeof(GpuReal)==sizeof(float))s.pThermalEnthalpyResidual[i]=value;
}
template<class State>
__device__ __forceinline__ void resetParticleThermalEnthalpyResidual(State& s,int i,int){
    storeParticleHeatRemainder(s,i,0);
}
template<bool InPlace=false,class State>
__device__ __forceinline__ void copyParticleThermalEnthalpyResidual(State& s,int i,int dst,int){
    if constexpr(sizeof(GpuReal)==sizeof(float)){
        auto* out=InPlace?s.pThermalEnthalpyResidual:s.compactPThermalEnthalpyResidual;
        out[dst]=s.pThermalEnthalpyResidual[i];
    }
}
template<class State>
__host__ __device__ __forceinline__ void swapParticleThermalEnthalpyResidual(State& s,int){
    if constexpr(sizeof(GpuReal)==sizeof(float)){
        auto* tmp=s.pThermalEnthalpyResidual;
        s.pThermalEnthalpyResidual=s.compactPThermalEnthalpyResidual;
        s.compactPThermalEnthalpyResidual=tmp;
    }
}

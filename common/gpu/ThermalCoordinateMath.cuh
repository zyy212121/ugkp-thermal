#pragma once
#include "../GpuPrecisionTypes.H"
#include <cmath>
namespace ugkp::gpu::thermalCoordinate {
__device__ inline GpuReal difference(const GpuReal* anchor,const GpuReal* offset,int to,int from){
    return (anchor[to]-anchor[from])+(offset[to]-offset[from]);
}
__device__ inline GpuReal faceValue(GpuReal a,GpuReal own,GpuReal b,GpuReal origin){
    return a*own+(origin?std::fma(a-GpuReal(1),origin,b):b);
}
__device__ inline GpuReal normalGradient(GpuReal a,GpuReal own,GpuReal b,GpuReal origin){
    return a*own+(origin?std::fma(a,origin,b):b);
}
__device__ inline GpuReal internalFlux(GpuReal upper,GpuReal lower,GpuReal own,GpuReal other,GpuReal origin){
    return origin?upper*(other-own)+(upper-lower)*(origin+own):upper*other-lower*own;
}
__device__ inline GpuReal boundaryFlux(GpuReal diagonal,GpuReal source,GpuReal own,GpuReal other,
    bool coupled,bool localNeighbour,GpuReal origin){
    if(!origin)return diagonal*own-(coupled?source*other:source);
    if(!coupled)return std::fma(diagonal,own,std::fma(diagonal,origin,-source));
    const GpuReal offset=localNeighbour?other:other-origin;
    return diagonal*(own-offset)+(diagonal-source)*(origin+offset);
}
}

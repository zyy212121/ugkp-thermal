#pragma once
#include "../GpuPrecisionTypes.H"
#include <cmath>
#include "CompensatedArithmetic.H"
namespace ugkp::gpu::thermalCoordinate {
// A common origin or a cell anchor sets the temperature coordinate. Carry its
// two-part offset through differences and boundary laws before rounding a flux.
struct AffineRemainder {
    GpuReal slope{},intercept{};
    static AffineRemainder fromHost(double a,double b){
        return {GpuReal(a-double(GpuReal(a))),GpuReal(b-double(GpuReal(b)))};
    }
};
struct BoundaryRemainder {
    AffineRemainder value,normal,diffusion;
};

struct Field {
    const GpuReal* high;
    const GpuReal* low;
    const GpuReal* anchors;
    GpuReal origin;
    __device__ CompensatedValue<GpuReal> offset(int i) const{return {high[i],low?low[i]:GpuReal(0)};}
    __device__ CompensatedValue<GpuReal> absolute(int i) const{return offset(i).shifted(anchors?anchors[i]:origin);}
    __device__ CompensatedValue<GpuReal> difference(int to,int from) const{
        auto result=offset(to).minus(offset(from));
        if(anchors){CompensatedValue<GpuReal> base{anchors[to],0};result.add(base.shifted(-anchors[from]));}
        return result;
    }
    __device__ CompensatedValue<GpuReal> affine(int cell,GpuReal factor,GpuReal intercept,
        AffineRemainder tail={},GpuReal slopeShift=0) const{
        auto slope=CompensatedValue<GpuReal>{factor,tail.slope};
        if(slopeShift)slope.add(slopeShift);
        CompensatedValue<GpuReal> value{intercept,tail.intercept};
        value.addProduct(slope.high,anchors?anchors[cell]:origin);
        value.addProduct(slope.high,offset(cell));
        if(slope.low)value.addProduct(slope.low,absolute(cell));
        return value;
    }
};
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

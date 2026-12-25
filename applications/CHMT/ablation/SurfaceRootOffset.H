#pragma once
#include "gpu/CompensatedArithmetic.H"

namespace chmt {
template<class Real> struct SurfaceBracketStep {
    Real previous=0;
    CHMT_HD Real trial(Real lo,Real hi,Real left,Real right,Real middle){
        const Real a=std::abs(left),b=std::abs(right),smaller=a<b?a:b;
        const bool stalled=previous>0&&smaller>=previous/Real(2);
        previous=stalled?Real(0):smaller;
        if(stalled||middle==lo||middle==hi)return middle;
        const Real fraction=smaller/(a+b);
        Real value=a<b?std::fma(fraction,hi-lo,lo):std::fma(fraction,lo-hi,hi);
        if(value==lo)value=std::nextafter(lo,hi);
        if(value==hi)value=std::nextafter(hi,lo);
        return value>lo&&value<hi?value:middle;
    }
};

// The endpoints already have opposite signs. Once their absolute temperatures
// round together, continue bisection in a local temperature coordinate.
template<class Real,class State,class Evaluate,class Tolerance>
CHMT_HD inline bool refineSurfaceRootOffset(Real lo,Real hi,Real leftResidual,
    Real temperatureTolerance,int remaining,bool& converged,State& state,Evaluate evaluate,Tolerance tolerance) {
    converged=false;
    Real lower=0,upper=hi-lo;
    State best=state;
    const bool leftPositive=leftResidual>0;
    for(int i=0;i<remaining;++i){
        const Real offset=lower+(upper-lower)*Real(.5);
        if(offset==lower||offset==upper)break;
        auto value=ugkp::gpu::CompensatedValue<Real>{lo,0}.shifted(offset);
        if(!evaluate(value,state))return false;
        if(std::abs(state.thermalResidual)<std::abs(best.thermalResidual))best=state;
        if(std::abs(state.thermalResidual)<=tolerance(state)
            &&(upper-lower<=temperatureTolerance||state.thermalResidual==0)){converged=true;break;}
        if((state.thermalResidual>0)==leftPositive)lower=offset;
        else upper=offset;
    }
    if(!converged)state=best;
    return true;
}
}

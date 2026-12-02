#pragma once
#include "gpu/CompensatedArithmetic.H"

namespace chmt {
// The endpoints already have opposite signs. Once their absolute temperatures
// round together, continue bisection in a local temperature coordinate.
template<class Real,class State,class Evaluate,class Tolerance>
CHMT_HD inline bool refineSurfaceRootOffset(Real lo,Real hi,Real leftResidual,
    Real temperatureTolerance,int remaining,bool& converged,State& state,Evaluate evaluate,Tolerance tolerance) {
    converged=false;
    Real lower=0,upper=hi-lo;
    const bool leftPositive=leftResidual>0;
    for(int i=0;i<remaining;++i){
        const Real offset=lower+(upper-lower)*Real(.5);
        if(offset==lower||offset==upper)break;
        auto value=ugkp::gpu::CompensatedValue<Real>{lo,0}.shifted(offset);
        if(!evaluate(value,state))return false;
        if(std::abs(state.thermalResidual)<=tolerance(state)
            &&(upper-lower<=temperatureTolerance||state.thermalResidual==0)){converged=true;break;}
        if((state.thermalResidual>0)==leftPositive)lower=offset;
        else upper=offset;
    }
    return true;
}
}

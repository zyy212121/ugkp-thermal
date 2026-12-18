#pragma once
#include "WallModelTypes.H"

namespace ugkwp { namespace gaswall { namespace detail {







template<class R> UGKWP_GAS_HD inline R equilibriumAdvectionBias(R halfPeclet){
    if(abs(halfPeclet)<R(0.125)){
        const R x=halfPeclet*halfPeclet;
        R series=R(1)/R(945)-x/R(9450);
        if constexpr(sizeof(R)>sizeof(float))series+=x*x/R(93555);
        return halfPeclet*(R(1)/R(6)+x*(-R(1)/R(90)+x*series));
    }
    return (R(1)/std::tanh(halfPeclet)-R(1)/halfPeclet)/R(2);
}

template<class R> UGKWP_GAS_HD inline R equilibriumDynamicViscosity(
 R rho,R wallStress,R y,R molecularViscosity,R kappa,R aPlus){
    if(y==0||wallStress==0||kappa==0)return R(0);
    const R momentumScale=::sqrt(rho*wallStress);
    const R yStar=y*momentumScale/molecularViscosity;
    const R damping=-::expm1(-yStar/aPlus);
    return kappa*y*momentumScale*damping*damping;
}


template<class R> UGKWP_GAS_HD inline R equilibriumLocalStressViscosity(
 R rho,R wallStress,R localStress,R y,R molecularViscosity,R kappa,R aPlus){
    if(y==0||wallStress==0||localStress==0||kappa==0)return R(0);
    const R yStar=y*::sqrt(rho*wallStress)/molecularViscosity;
    const R damping=-::expm1(-yStar/aPlus);
    return kappa*y*::sqrt(rho*localStress)*damping*damping;
}
}}}

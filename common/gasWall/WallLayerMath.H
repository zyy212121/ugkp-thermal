#pragma once
#include "WallIntervalMobility.H"
namespace ugkwp { namespace gaswall { namespace detail {

template<class R> UGKWP_GAS_HD inline R centeredDerivative(R left,R center,R right,R hLeft,R hRight){
    return hRight*(center-left)/(hLeft*(hLeft+hRight))+hLeft*(right-center)/(hRight*(hLeft+hRight));
}

template<class R> UGKWP_GAS_HD inline R powerValue(R a,R b,R ya,R yb,R y){
    if(!(a>0&&b>0&&ya>0))return a+(b-a)*(y-ya)/(yb-ya);
    const R exponent=std::log(b/a)/std::log(yb/ya);
    return a*std::exp(exponent*std::log(y/ya));
}
template<class R> UGKWP_GAS_HD inline R powerGradient(R a,R b,R ya,R yb,R y){
    if(!(a>0&&b>0&&ya>0))return (b-a)/(yb-ya);
    const R exponent=std::log(b/a)/std::log(yb/ya);
    return exponent*powerValue(a,b,ya,yb,y)/y;
}
template<class R> UGKWP_GAS_HD inline R powerIntegral(R a,R b,R ya,R yb,R lo,R hi){
    const R exponent=std::log(b/a)/std::log(yb/ya),e=exponent+R(1);
    const R value=powerValue(a,b,ya,yb,lo),logarithm=std::log(hi/lo);
    return value*lo*(e==R(0)?logarithm:(std::expm1(e*logarithm)/e));
}
template<class R> UGKWP_GAS_HD inline R omegaSquareAverage(R a,R b,R c,R ya,R yb,R yc){
    const R lo=(ya+yb)/R(2),hi=(yb+yc)/R(2);
    return (powerIntegral(a*a,b*b,ya,yb,lo,yb)+powerIntegral(b*b,c*c,yb,yc,yb,hi))/(hi-lo);
}


template<class R> UGKWP_GAS_HD inline R omegaGradientFit(R left,R right){
    if(left<=0||right<=0)return R(1);
    const R mid=(left+right)/R(2),ratio=left*right/(mid*mid);return ratio*ratio;
}




template<class R> UGKWP_GAS_HD inline R omegaInverseSquareValue(R a,R b,R ya,R yb,R y){
    if(y==ya||a==b)return a;
    if(y==yb)return b;
    const R wa=(ya/y)*(ya/y)*((yb-y)/(yb-ya))*((yb+y)/(yb+ya));
    const R wb=(yb/y)*(yb/y)*((y-ya)/(yb-ya))*((y+ya)/(yb+ya));
    return wa*a+wb*b;
}


template<class R> UGKWP_GAS_HD inline R omegaInverseSquareIntegral(R a,R b,R ya,R yb,R lo,R hi){
    if(hi==lo)return R(0);
    const R left=omegaInverseSquareValue(a,b,ya,yb,lo);
    const R right=omegaInverseSquareValue(a,b,ya,yb,hi),q=lo/hi;
    const R mean=(q*(R(1)+R(3)*q)*left*left+R(4)*q*left*right
        +(R(3)+q)*right*right)/(R(3)*(R(1)+q)*(R(1)+q));
    return (hi-lo)*mean;
}
template<class R> UGKWP_GAS_HD inline R omegaInverseSquareAverage(R a,R b,R c,R ya,R yb,R yc){
    const R lo=(ya+yb)/R(2),hi=(yb+yc)/R(2);
    return (omegaInverseSquareIntegral(a,b,ya,yb,lo,yb)
        +omegaInverseSquareIntegral(b,c,yb,yc,yb,hi))/(hi-lo);
}
template<class R> UGKWP_GAS_HD inline R omegaDestructionFit(R y,R faceLeft,R faceRight){
    const R a=y/faceLeft,b=y/faceRight;
    return a*a*b*b*(faceRight/faceLeft+R(1)+faceLeft/faceRight)/R(3);
}




template<class R> UGKWP_GAS_HD inline R nearWallKShape(R y,R y1,R ell,R p,R advection){
    if(y<=0)return R(0);
    R shape;
    if(ell<=0)shape=std::pow(y/y1,p);
    else {const R exponent=R(2)*p-R(1);
        const R numerator=-std::expm1(-exponent*std::log1p(y/ell));
        const R denominator=-std::expm1(-exponent*std::log1p(y1/ell));
        shape=std::pow((y+ell)/(y1+ell),p)*numerator/denominator;}
    return shape*std::exp(advection*(y-y1));
}
template<class R> UGKWP_GAS_HD inline R nearWallKDerivative(R y,R y1,R ell,R p,R advection){
    const R shape=nearWallKShape(y,y1,ell,p,advection);
    if(ell<=0)return shape*(p/y+advection);
    const R exponent=R(2)*p-R(1);
    const R correction=exponent/((y+ell)*std::expm1(exponent*std::log1p(y/ell)));
    return shape*(p/(y+ell)+correction+advection);
}
template<class R> UGKWP_GAS_HD inline R nearWallKDerivativeAtWall(R y1,R ell,R p,R advection){
    if(ell<=0)return R(0);
    const R exponent=R(2)*p-R(1),denominator=-std::expm1(-exponent*std::log1p(y1/ell));
    return exponent/ell*std::pow(ell/(y1+ell),p)/denominator*std::exp(-advection*y1);
}


}}}

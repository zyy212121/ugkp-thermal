#pragma once
#include "WallIntervalMobility.H"
namespace ugkwp { namespace gaswall { namespace detail {

template<class R> UGKWP_GAS_HD inline R centeredDerivative(R left,R center,R right,R hLeft,R hRight){
    return hRight*(center-left)/(hLeft*(hLeft+hRight))+hLeft*(right-center)/(hRight*(hLeft+hRight));
}

template<class R> UGKWP_GAS_HD inline R powerValue(R a,R b,R ya,R yb,R y){
    if(!(a>0&&b>0&&ya>0))return a+(b-a)*(y-ya)/(yb-ya);
    const R exponent=::logf(b/a)/::logf(yb/ya);
    return a*::expf(exponent*::logf(y/ya));
}
template<class R> UGKWP_GAS_HD inline R powerGradient(R a,R b,R ya,R yb,R y){
    if(!(a>0&&b>0&&ya>0))return (b-a)/(yb-ya);
    const R exponent=::logf(b/a)/::logf(yb/ya);
    return exponent*powerValue(a,b,ya,yb,y)/y;
}
template<class R> UGKWP_GAS_HD inline R powerIntegral(R a,R b,R ya,R yb,R lo,R hi){
    const R exponent=::logf(b/a)/::logf(yb/ya),e=exponent+R(1);
    const R value=powerValue(a,b,ya,yb,lo),logarithm=::logf(hi/lo);
    return value*lo*(e==R(0)?logarithm:(::expm1f(e*logarithm)/e));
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
    if(ell<=0)shape=::powf(y/y1,p);
    else {const R exponent=R(2)*p-R(1);
        const R numerator=-::expm1f(-exponent*::log1pf(y/ell));
        const R denominator=-::expm1f(-exponent*::log1pf(y1/ell));
        shape=::powf((y+ell)/(y1+ell),p)*numerator/denominator;}
    return shape*::expf(advection*(y-y1));
}
template<class R> UGKWP_GAS_HD inline R nearWallKDerivative(R y,R y1,R ell,R p,R advection){
    const R shape=nearWallKShape(y,y1,ell,p,advection);
    if(ell<=0)return shape*(p/y+advection);
    const R exponent=R(2)*p-R(1);
    const R correction=exponent/((y+ell)*::expm1f(exponent*::log1pf(y/ell)));
    return shape*(p/(y+ell)+correction+advection);
}
template<class R> UGKWP_GAS_HD inline R nearWallKDerivativeAtWall(R y1,R ell,R p,R advection){
    if(ell<=0)return R(0);
    const R exponent=R(2)*p-R(1),denominator=-::expm1f(-exponent*::log1pf(y1/ell));
    return exponent/ell*::powf(ell/(y1+ell),p)/denominator*::expf(-advection*y1);
}


template<class R> UGKWP_GAS_HD inline R logSlopeRemainder(R x){
    if(::fabsf(x)<=R(0.125f)){
      R q=R(1)/R(19);

      q=R(1)/R(18)-x*q;
      q=R(1)/R(17)-x*q;
      q=R(1)/R(16)-x*q;
      q=R(1)/R(15)-x*q;
      q=R(1)/R(14)-x*q;
      q=R(1)/R(13)-x*q;
      q=R(1)/R(12)-x*q;
      q=R(1)/R(11)-x*q;
      q=R(1)/R(10)-x*q;
      q=R(1)/R(9)-x*q;
      q=R(1)/R(8)-x*q;
      q=R(1)/R(7)-x*q;
      q=R(1)/R(6)-x*q;
      q=R(1)/R(5)-x*q;
      q=R(1)/R(4)-x*q;
      q=R(1)/R(3)-x*q;
      q=R(1)/R(2)-x*q;
      return q;
    }
    return (R(1)-::log1pf(x)/x)/x;
}



template<class R> UGKWP_GAS_HD inline R logShearDerivative(R left,R center,R right,R hLeft,R hRight,R y){
    if(y>hLeft){
      const R qLeft=logSlopeRemainder(-hLeft/y);
      const R qRight=logSlopeRemainder(hRight/y);


      const R spacing=max(hLeft,hRight),a=hLeft/spacing,b=hRight/spacing;
      const R weight=b*qRight/(a*qLeft+b*qRight);
      return weight*(center-left)/hLeft+(R(1)-weight)*(right-center)/hRight;
    }
    return centeredDerivative(left,center,right,hLeft,hRight);
}
}}}

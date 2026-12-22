#pragma once
#include "WallModelTypes.H"
namespace ugkwp { namespace gaswall { namespace detail {

template<class R> UGKWP_GAS_HD inline R transportConductance(R a,R b){
    if(a==b)return a;
    if(a==0||b==0)return R(0);
    const R sign=a<0&&b<0?R(-1):R(1);
    a*=sign;b*=sign;
    if(!(a>0&&b>0))return std::numeric_limits<R>::quiet_NaN();
    const R low=min(a,b),high=max(a,b),difference=high-low;
    const bool ratioOverflows=low<R(1)&&difference>std::numeric_limits<R>::max()*low;
    const R logarithm=ratioOverflows?(std::log(high)-std::log(low)): std::log1p(difference/low);
    return sign*difference/logarithm;
}



template<class R> UGKWP_GAS_HD inline R thermalWorkVelocityWeight(R muA,R muB,R bA,R bB){
    if(!(muA>0&&muB>0&&bA>0&&bB>0))return R(.5);


    const bool reversed=muB<muA;
    if(reversed){R swap=muA;muA=muB;muB=swap;swap=bA;bA=bB;bB=swap;}
    const R difference=muB-muA;
    if(difference==0)return R(.5);
    const bool wide=muA<R(1)&&difference>std::numeric_limits<R>::max()*muA;
    const R logarithm=wide?(std::log(muB)-std::log(muA)): std::log1p(difference/muA);
    const R g=R(.2886751345948128822545743902509787),t[2]={R(.5)-g,R(.5)+g};
    R weights[2],logWeights[2];bool useLogs=wide;
    for(int j=0;j<2;++j){
        if(wide){
            const R logMu=std::log(muA)+t[j]*logarithm,mu=std::exp(logMu);


            const R logPosition=logMu-std::log(muB)+std::log1p(-muA/mu)-std::log1p(-muA/muB);
            const R position=std::exp(logPosition);
            const R left=std::log(bA)+std::log1p(-position),right=std::log(bB)+logPosition;
            const R largest=max(left,right);
            const R logB=largest+std::log(std::exp(left-largest)+std::exp(right-largest));
            logWeights[j]=logMu-logB;
        }else{
            const R relative=std::expm1(t[j]*logarithm);
            const R position=muA*relative/difference,mu=muA*(R(1)+relative);
            const R b=(R(1)-position)*bA+position*bB;
            weights[j]=mu/b;
            if(!(weights[j]>0&&weights[j]<=std::numeric_limits<R>::max())){
                logWeights[j]=std::log(mu)-std::log(b);useLogs=true;}
        }
    }
    if(useLogs){
        if(!wide)for(int j=0;j<2;++j)
            if(weights[j]>0&&weights[j]<=std::numeric_limits<R>::max())logWeights[j]=std::log(weights[j]);
        const R largest=max(logWeights[0],logWeights[1]);
        for(int j=0;j<2;++j)weights[j]=std::exp(logWeights[j]-largest);}
    else {const R largest=max(weights[0],weights[1]);
        for(int j=0;j<2;++j)weights[j]/=largest;}
    const R result=(weights[0]*t[0]+weights[1]*t[1])/(weights[0]+weights[1]);
    return reversed?R(1)-result:result;
}

}}}

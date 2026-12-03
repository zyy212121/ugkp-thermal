#pragma once
#include "WallModelTypes.H"
#include "../gpu/CompensatedArithmetic.H"

namespace ugkwp { namespace gaswall { namespace detail {

template<class R>
using WallPair=ugkp::gpu::CompensatedValue<R>;

template<class R> UGKWP_GAS_HD inline WallPair<R> wallPairRoot(WallPair<R> x){
    const R root=std::sqrt(x.high);
    if(!(root>0) || !gasFinite(root))return {root,R(0)};
    // The FMA recovers the residual before the last square-root rounding.
    return WallPair<R>{root,R(0)}.shifted(
        ((std::fma(-root,root,x.high)+x.low)/root)*R(0.5));
}

// The standard transport models are templated on the arithmetic type.
// This adapter reuses their composition, admissibility and Wilke mixing logic.
template<class R> struct WallTransportValue {
    WallPair<R> value{};
    UGKWP_GAS_HD WallTransportValue()=default;
    UGKWP_GAS_HD WallTransportValue(R x):value{x,R(0)}{}
    UGKWP_GAS_HD explicit WallTransportValue(WallPair<R> x):value(x){}
    UGKWP_GAS_HD WallTransportValue& operator+=(WallTransportValue x){
        value.add(x.value);return *this;
    }
    UGKWP_GAS_HD friend WallTransportValue operator+(WallTransportValue a,WallTransportValue b){
        a+=b;return a;
    }
    UGKWP_GAS_HD friend WallTransportValue operator*(WallTransportValue a,WallTransportValue b){
        return WallTransportValue(a.value.times(b.value));
    }
    UGKWP_GAS_HD friend WallTransportValue operator/(WallTransportValue a,WallTransportValue b){
        return WallTransportValue(a.value.dividedBy(b.value));
    }
    UGKWP_GAS_HD friend bool operator==(WallTransportValue a,WallTransportValue b){
        return a.value.high==b.value.high && a.value.low==b.value.low;
    }
    UGKWP_GAS_HD friend bool operator<(WallTransportValue a,WallTransportValue b){
        return a.value.less(b.value);
    }
    UGKWP_GAS_HD friend bool operator>(WallTransportValue a,WallTransportValue b){return b<a;}
    UGKWP_GAS_HD friend bool operator<=(WallTransportValue a,WallTransportValue b){return a<b || a==b;}
    UGKWP_GAS_HD friend bool gasFinite(WallTransportValue a){
        return ugkwp::gasFinite(a.value.high) && ugkwp::gasFinite(a.value.low);
    }
};
}}}

namespace ugkwp {
template<class R> struct MolecularTransportMath<gaswall::detail::WallTransportValue<R>> {
    using V=gaswall::detail::WallTransportValue<R>;
    UGKWP_GAS_HD static V root(V x){return V(gaswall::detail::wallPairRoot(x.value));}
    UGKWP_GAS_HD static V invalid(){return V(gasThermoDetail::invalidValue<R>());}
};
}

namespace ugkwp { namespace gaswall { namespace detail {

template<int N,class R,class T> UGKWP_GAS_HD inline WallPair<R> wallPairViscosity(
    const MolecularViscosityView<T>& model,R constant,WallPair<R> temperature,const R* mass){
    if(model.model==MolecularViscosityModel::Constant)return {constant,R(0)};
    using V=WallTransportValue<R>;
    V fractions[N];
    if(mass)for(int i=0;i<N;++i)fractions[i]=V(mass[i]);
    return molecularViscosity<N>(model,V(constant),V(temperature),mass?fractions:nullptr).value;
}

template<int N,class R,class T> UGKWP_GAS_HD inline WallPair<R> wallPairPrandtl(
    const MolecularViscosityView<T>& model,R constant,const R* mass){
    if(model.prandtlSpecies<0)return {constant,R(0)};
    using V=WallTransportValue<R>;
    V fractions[N];
    if(mass)for(int i=0;i<N;++i)fractions[i]=V(mass[i]);
    return molecularPrandtl<N>(model,V(constant),mass?fractions:nullptr).value;
}

// atanh(x)/x for |x| <= (sqrt(2)-1)/(sqrt(2)+1). The neglected
// geometric tail is smaller than epsilon squared for both build precisions.
template<class R> UGKWP_GAS_HD inline WallPair<R> wallAtanhRatio(WallPair<R> x){
    const auto square=x.times(x);
    WallPair<R> result{R(1),R(0)},power=square;
    const R floor=std::numeric_limits<R>::epsilon()*std::numeric_limits<R>::epsilon()/R(16);
    for(int k=1; k<=std::numeric_limits<R>::digits/2 && power.high>floor; ++k){
        result.add(power.dividedBy({R(2*k+1),R(0)}));
        power=power.times(square);
    }
    return result;
}

template<class R> UGKWP_GAS_HD inline WallPair<R> wallScalePair(WallPair<R> x,int exponent){
    return {std::ldexp(x.high,exponent),std::ldexp(x.low,exponent)};
}

template<class R> UGKWP_GAS_HD inline WallPair<R> wallLogTwo(){
    if constexpr(sizeof(R)==sizeof(float))
        return {R(0x1.62e43p-1f),R(-0x1.05c61p-29f)};
    else
        return {R(0x1.62e42fefa39efp-1),R(0x1.abc9e3b39803fp-56)};
}

template<class R> UGKWP_GAS_HD inline WallPair<R> wallPairLogMean(WallPair<R> a,WallPair<R> b){
    if(a.high==b.high && a.low==b.low)return a;
    if(a.high==0 || b.high==0)return {};
    const bool negative=a.high<0 && b.high<0;
    if(negative){a={-a.high,-a.low};b={-b.high,-b.low};}
    if(!(a.high>0 && b.high>0) || !gasFinite(a.high) || !gasFinite(b.high))
        return {gasThermoDetail::invalidValue<R>(),R(0)};
    if(b.less(a)){const auto swap=a;a=b;b=swap;}
    // Power-of-two scaling gives both numbers a safe common exponent even
    // when the unscaled sum would overflow or its half would underflow.
    int exponentA=0,exponentB=0;
    std::frexp(a.high,&exponentA);std::frexp(b.high,&exponentB);
    const auto hi=wallScalePair(b,-exponentB);
    auto lo=wallScalePair(a,-exponentA);
    const int gap=exponentB-exponentA;
    WallPair<R> result;
    if(gap<=1){
        const auto scaledLo=wallScalePair(lo,-gap);
        const auto diff=hi.minus(scaledLo);
        // For neighboring endpoints avoid subtracting logarithms.
        if(diff.high<=R(0.25)*scaledLo.high){
            auto mid=scaledLo;mid.add(diff.times(R(.5)));
            const auto t=diff.times(R(.5)).dividedBy(mid);
            result=wallScalePair(mid.dividedBy(wallAtanhRatio(t)),exponentB);
            return negative?WallPair<R>{-result.high,-result.low}:result;
        }
    }
    int power=gap;
    if(hi.high>R(1.4142135623730950488)*lo.high){lo=wallScalePair(lo,1);++power;}
    else if(lo.high>R(1.4142135623730950488)*hi.high){lo=wallScalePair(lo,-1);--power;}
    auto sum=hi;sum.add(lo);
    const auto t=hi.minus(lo).dividedBy(sum);
    auto logarithm=wallLogTwo<R>().times(R(power));
    logarithm.add(t.times(R(2)).times(wallAtanhRatio(t)));
    const auto scaledDifference=hi.minus(wallScalePair(a,-exponentB));
    result=wallScalePair(scaledDifference.dividedBy(logarithm),exponentB);
    return negative?WallPair<R>{-result.high,-result.low}:result;
}
}}}

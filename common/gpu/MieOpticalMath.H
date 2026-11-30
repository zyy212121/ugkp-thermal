#ifndef UGKP_GPU_MIE_OPTICAL_MATH_H
#define UGKP_GPU_MIE_OPTICAL_MATH_H
#include "RadiationPrecision.H"
#include <cmath>
#include <cstddef>
#ifdef __CUDACC__
#define UGKP_MIE_HD __host__ __device__
#else
#define UGKP_MIE_HD
#endif
namespace ugkp { namespace gpu {
template<class Real>
inline constexpr Real radiationFourPi=Real(12.56637061435917295385057353311801153679);

template<class Real> UGKP_MIE_HD inline Real bandBlackIntensity(Real temperature,Real band){
    const Real square=temperature*temperature;
    return band*Real(5.670374419e-8)*square*square/(radiationFourPi<Real>/Real(4));
}
struct MieOpticalTableView {
    int temperatures=0,diameters=0,angles=0;
    const RadiationReal *temperature=nullptr,*diameter=nullptr,*mu=nullptr,*band=nullptr;
    const RadiationReal *absorption=nullptr,*scattering=nullptr,*extinction=nullptr,*phase=nullptr;
};
struct MieBracket {std::size_t lo=0;RadiationReal weight=0;};
struct MieOpticalQuery {RadiationReal diameter=0,temperature=0,mu=0;};
struct MieOpticalResult {RadiationReal absorption=0,scattering=0,extinction=0,band=0,phase=0,asymmetry=0;};
UGKP_MIE_HD inline MieBracket mieLinearBracket(const RadiationReal* axis,int size,RadiationReal value){
    if(value<=axis[0])return {0,0};
    const std::size_t last=size-1;
    if(value>=axis[last])return {last-1,1};
    std::size_t first=0,count=size;
    while(count){const auto step=count/2,middle=first+step;
        if(!(value<axis[middle])){first=middle+1;count-=step+1;}else count=step;}
    const auto clipped=first<last?first:last;
    const auto hi=clipped<1?1:clipped;
    return {hi-1,(value-axis[hi-1])/(axis[hi]-axis[hi-1])};
}
UGKP_MIE_HD inline MieBracket mieLogBracket(const RadiationReal* axis,int size,RadiationReal value){
    if(!(value>0)||!std::isfinite(value))value=axis[0];
    auto result=mieLinearBracket(axis,size,value);

    const RadiationReal lower=axis[result.lo],upper=axis[result.lo+1];
    const RadiationReal boundedUpper=value<upper?value:upper;
    const RadiationReal bounded=lower<boundedUpper?boundedUpper:lower;
    const RadiationReal a=std::log(lower),z=std::log(upper),v=std::log(bounded);
    result.weight=(v-a)/(z-a);return result;
}
UGKP_MIE_HD inline RadiationReal mieBlend(RadiationReal a,RadiationReal b,RadiationReal weight){return a+weight*(b-a);}
UGKP_MIE_HD inline RadiationReal mieBilinear(const RadiationReal* values,int nt,const MieBracket& d,const MieBracket& t){
    const auto a=d.lo*nt+t.lo,c=(d.lo+1)*nt+t.lo;
    return mieBlend(mieBlend(values[a],values[a+1],t.weight),mieBlend(values[c],values[c+1],t.weight),d.weight);
}
UGKP_MIE_HD inline RadiationReal mieBand(const MieOpticalTableView& table,RadiationReal temperature){
    const auto t=mieLinearBracket(table.temperature,table.temperatures,temperature);
    return mieBlend(table.band[t.lo],table.band[t.lo+1],t.weight);
}
UGKP_MIE_HD inline RadiationReal miePhaseAt(const MieOpticalTableView& table,const MieBracket& d,
    const MieBracket& t,const MieBracket& m){
    const auto a=d.lo*table.temperatures+t.lo,b=a+1,c=(d.lo+1)*table.temperatures+t.lo,e=c+1;
    const RadiationReal q=mieBilinear(table.scattering,table.temperatures,d,t);
    if(q==0)return 1;
    const RadiationReal av=table.scattering[a]*mieBlend(table.phase[a*table.angles+m.lo],table.phase[a*table.angles+m.lo+1],m.weight);
    const RadiationReal bv=table.scattering[b]*mieBlend(table.phase[b*table.angles+m.lo],table.phase[b*table.angles+m.lo+1],m.weight);
    const RadiationReal cv=table.scattering[c]*mieBlend(table.phase[c*table.angles+m.lo],table.phase[c*table.angles+m.lo+1],m.weight);
    const RadiationReal ev=table.scattering[e]*mieBlend(table.phase[e*table.angles+m.lo],table.phase[e*table.angles+m.lo+1],m.weight);
    return mieBlend(mieBlend(av,bv,t.weight),mieBlend(cv,ev,t.weight),d.weight)/q;
}
UGKP_MIE_HD inline RadiationReal miePhase(const MieOpticalTableView& table,RadiationReal diameter,RadiationReal temperature,RadiationReal mu){
    return miePhaseAt(table,mieLogBracket(table.diameter,table.diameters,diameter),
        mieLinearBracket(table.temperature,table.temperatures,temperature),mieLinearBracket(table.mu,table.angles,mu));
}
struct MieTransportOptics {RadiationReal absorption,scattering,band;};

UGKP_MIE_HD inline MieTransportOptics mieTransportOptics(const MieOpticalTableView& table,
    const MieBracket& d,const MieBracket& t){
    return {mieBilinear(table.absorption,table.temperatures,d,t),
        mieBilinear(table.scattering,table.temperatures,d,t),
        mieBlend(table.band[t.lo],table.band[t.lo+1],t.weight)};
}

UGKP_MIE_HD inline RadiationReal mieAsymmetry(const MieOpticalTableView& table,
    const MieBracket& d,const MieBracket& t){
    RadiationReal denominator=0,moment=0;
    RadiationReal previous=miePhaseAt(table,d,t,mieLinearBracket(table.mu,table.angles,table.mu[0]));
    for(int i=1;i<table.angles;++i){
        const RadiationReal current=miePhaseAt(table,d,t,mieLinearBracket(table.mu,table.angles,table.mu[i]));
        const RadiationReal delta=table.mu[i]-table.mu[i-1];
        denominator+=RadiationReal(.5)*(previous+current)*delta;
        moment+=RadiationReal(.5)*(table.mu[i-1]*previous+table.mu[i]*current)*delta;previous=current;
    }
    const RadiationReal value=moment/denominator;
    const RadiationReal upper=1<value?1:value;
    return -1>upper?-1:upper;
}

UGKP_MIE_HD inline MieOpticalResult mieOpticalProperties(const MieOpticalTableView& table,const MieOpticalQuery& query){
    const auto d=mieLogBracket(table.diameter,table.diameters,query.diameter);
    const auto t=mieLinearBracket(table.temperature,table.temperatures,query.temperature);
    const auto transport=mieTransportOptics(table,d,t);
    return {transport.absorption,transport.scattering,mieBilinear(table.extinction,table.temperatures,d,t),
        transport.band,miePhaseAt(table,d,t,mieLinearBracket(table.mu,table.angles,query.mu)),
        mieAsymmetry(table,d,t)};
}
}}
#undef UGKP_MIE_HD
#endif

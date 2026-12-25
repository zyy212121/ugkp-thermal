#pragma once
#include <cmath>

#ifdef __CUDACC__
#define UGKP_DIAMETER_HD __host__ __device__
#else
#define UGKP_DIAMETER_HD
#endif

namespace ugkwp {

template<class T> struct InjectionDiameterBand {
    T lower,scale,upper;
};

struct InjectionDiameterKnot {
    double time;
    InjectionDiameterBand<double> primary,secondary;
    double secondaryMassFraction;
};

template<class T> struct InjectionDiameterMixture {
    InjectionDiameterBand<T> primary,secondary;
    T secondaryMassFraction;
};

inline bool validInjectionBand(InjectionDiameterBand<double> x,double lower,double upper)
{
    return x.lower>0 && lower<=x.lower && x.lower<=x.scale &&
           x.scale<=x.upper && x.upper<=upper && std::isfinite(x.upper);
}

template<class T>
UGKP_DIAMETER_HD inline InjectionDiameterBand<T> interpolateInjectionBand
(InjectionDiameterBand<double> a,InjectionDiameterBand<double> b,double w)
{
    return {T((1-w)*a.lower+w*b.lower),T((1-w)*a.scale+w*b.scale),
            T((1-w)*a.upper+w*b.upper)};
}

template<class T>
UGKP_DIAMETER_HD inline InjectionDiameterMixture<T> inletDiameterAt
(const InjectionDiameterKnot* table,int count,double time)
{
    int lo=0,hi=count-1;
    while(hi-lo>1)
    {
        const int mid=lo+(hi-lo)/2;
        if(time<table[mid].time) hi=mid;
        else lo=mid;
    }
    const auto& a=table[lo];
    const auto& b=table[hi];
    const double w=lo==hi || time<=a.time ? 0.0 :
        time>=b.time ? 1.0 : (time-a.time)/(b.time-a.time);
    const double p=(1-w)*a.secondaryMassFraction+w*b.secondaryMassFraction;
    if(p>=1) return {interpolateInjectionBand<T>(a.secondary,b.secondary,w),{},T(0)};
    const auto first=interpolateInjectionBand<T>(a.primary,b.primary,w);
    if(p<=0) return {first,{},T(0)};
    return {first,interpolateInjectionBand<T>(a.secondary,b.secondary,w),T(p)};
}

}
#undef UGKP_DIAMETER_HD

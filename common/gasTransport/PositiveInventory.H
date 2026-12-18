#pragma once
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <limits>
#if defined(__CUDACC__)
#define UGKP_INVENTORY_HD __host__ __device__
#else
#define UGKP_INVENTORY_HD
#endif
namespace ugkwp {





template<int Species,class R>
UGKP_INVENTORY_HD inline R speciesMassDefect(R sum,R density)
{
    const R difference=sum-density;
    constexpr R tolerance=R(Species)*std::numeric_limits<R>::epsilon();
    return std::abs(difference)<=tolerance*density?R(0):difference;
}

template<int Species,class R,class Scale>
UGKP_INVENTORY_HD inline void rescaleSpeciesInventory(
    R before,R after,const R* source,std::size_t inStride,R* result,std::size_t outStride,Scale scale)
{
    R oldSum=0,newSum=0;
    bool admissible=before>R(0)&&after>R(0);
    for(int j=0;j<Species;++j)
    {
        const R a=source[j*inStride],b=scale(a);
        result[j*outStride]=b;
        admissible=admissible&&a>=R(0)&&b>=R(0);
        oldSum+=a;
        newSum+=b;
    }
    if(!admissible||speciesMassDefect<Species>(newSum,after)==R(0)
        ||speciesMassDefect<Species>(oldSum,before)!=R(0))return;
    constexpr R bound=R(2*Species+4)*std::numeric_limits<R>::epsilon();
    if(!(std::abs(newSum-after)<=bound*after))return;
    R largest=0,independent=0;
    std::size_t dependent=0;
    for(int j=0;j<Species;++j)
    {
        const R x=result[j*outStride];
        if(x>largest){independent+=largest;largest=x;dependent=j*outStride;}
        else independent+=x;
    }
    const R replacement=after-independent;
    if(replacement>=R(0)&&std::abs(replacement-largest)<=bound*after)result[dependent]=replacement;
}

template<class R,class Volume,class Time>
UGKP_INVENTORY_HD inline R inventoryOutflowScale(R density,Volume volume,Time dt,R outflow)
{
    if(!(dt>R(0)) || !(outflow>R(0)))return R(1);
    if(density<=R(0))return R(0);
    int ed,ev,et,ef;
    const R md=R(::frexp(density,&ed)),mv=R(::frexp(volume,&ev));
    const R mt=R(::frexp(dt,&et)),mf=R(::frexp(outflow,&ef));
    const R fraction=R(::ldexp((md*mv)/(mt*mf),ed+ev-et-ef));
    if(!(fraction<R(1)))return R(1);
    const R scale=R(.999)*fraction;


    if constexpr(std::is_same<R,float>::value)return ::nextafterf(scale,0.f);
    else return R(::nextafter(double(scale),0.));
}







template<class R>
UGKP_INVENTORY_HD inline R scaleInventoryFlux(R flux,R factor)
{
    const R scaled=flux*factor;
    if(factor>R(0) && factor<R(1) && scaled!=R(0)
        && ::fabs(scaled)<=std::numeric_limits<R>::min())
    {
        if constexpr(std::is_same<R,float>::value)return ::nextafterf(scaled,0.f);
        else return R(::nextafter(double(scaled),0.));
    }
    return scaled;
}

}
#undef UGKP_INVENTORY_HD

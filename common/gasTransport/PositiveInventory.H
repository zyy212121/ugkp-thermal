#pragma once
#include "../gasNumerics/TransportStability.H"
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

// Bound a donor by *outgoing* fluxes only. A shared face is scaled once
// at both ends. The reserve covers the face sum and the conservative update,
// and is only used at exhaustion, not on ordinary advective fluxes.
template<class R>
UGKP_INVENTORY_HD inline R inventoryReserve(int faces)
{
    const R rounding=(R(8)+R(2)*R(faces))*std::numeric_limits<R>::epsilon();
    return rounding<R(1)?R(1)-rounding:R(0);
}

template<class R,class Volume,class Time>
UGKP_INVENTORY_HD inline R inventoryOutflowScale(R density,Volume volume,Time dt,R outflow,int faces=1)
{
    if(!(dt>Time(0))||!(outflow>R(0)))return R(1);
    if(density<=R(0)||volume<=Volume(0))return R(0);
    const R available=density*R(volume),demand=R(dt)*outflow;
    const R reserve=inventoryReserve<R>(faces);
    // Normal products need neither exponent extraction nor a division in
    // the common, unconstrained case. Keep a scaled fallback at both extremes.
    const R tiny=std::numeric_limits<R>::min(),huge=std::numeric_limits<R>::max();
    if(available>=tiny&&available<=huge&&demand>=tiny&&demand<=huge
        &&R(volume)>=tiny&&R(dt)>=tiny)
        return transport::fraction(available,demand,reserve,true);
    int ed,ev,et,ef;
    const R md=R(std::frexp(density,&ed)),mv=R(std::frexp(volume,&ev));
    const R mt=R(std::frexp(dt,&et)),mf=R(std::frexp(outflow,&ef));
    const R ratio=std::ldexp((md*mv)/(mt*mf),ed+ev-et-ef);
    if(ratio*reserve>=R(1))return R(1);
    return std::nextafter(reserve*ratio,R(0));
}

// A coupled boundary has already published a paired mass and heat exchange.
// Reserve it before limiting the remaining outflow. A deficit in the prescribed
// exchange itself cannot be fixed by scaling just the gas side.
template<class R,class Volume,class Time>
UGKP_INVENTORY_HD inline R inventoryAfterExchange(
    R density,Volume volume,Time dt,R fixed,R ordinary,int faces)
{
    if(!(fixed>R(0)))return inventoryOutflowScale(density,volume,dt,ordinary,faces);
    if(!(dt>Time(0)))return R(1);
    if(density<=R(0)||volume<=Volume(0))return R(-1);
    const R reserve=inventoryReserve<R>(faces);
    // This branch is taken only for constrained owners of an exchanging wall.
    // Normalize all three products with a common exponent before subtraction.
    int ed,ev,et,ef,eo;
    const R md=R(std::frexp(density,&ed)),mv=R(std::frexp(volume,&ev));
    const R mt=R(std::frexp(dt,&et)),mf=R(std::frexp(fixed,&ef));
    const R mo=R(std::frexp(ordinary,&eo));
    const R stock=md*mv;
    const R prescribed=std::ldexp(mt*mf,et+ef-ed-ev);
    if(prescribed>stock)return R(-1);
    if(!(ordinary>R(0)))return R(1);
    const R rest=stock*reserve-prescribed;
    if(!(rest>R(0)))return R(0);
    const R demand=std::ldexp(mt*mo,et+eo-ed-ev);
    return transport::fraction(rest,demand,R(1),false);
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

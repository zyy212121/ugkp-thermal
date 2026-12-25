#pragma once
#include "GasModel.H"
#include <cmath>
#include <algorithm>

namespace ugkwp {

template<class R,int N>
UGKWP_GAS_HD inline int largestSpecies(const R (&x)[N]) noexcept
{
    int index=N-1;
    R largest=x[index];
    for(int k=0;k<N-1;++k)
        if(x[k]>largest){largest=x[k];index=k;}
    return index;
}

template<class R,int N>
UGKWP_GAS_HD inline R closeSpeciesTotal(R (&x)[N],int carrier,R total) noexcept
{
    R sum=0;
    for(int k=0;k<N;++k)if(k!=carrier)sum+=x[k];
    const R value=total-sum;
    for(int k=0;k<N;++k)if(k==carrier)x[k]=value;
    return value;
}

template<int N,class R>
UGKWP_GAS_HD inline R speciesFluxTolerance(R total,R magnitude) noexcept
{
    return R(8*N)*std::numeric_limits<R>::epsilon()*std::max(std::abs(total),magnitude);
}

template<class R,int N>
UGKWP_GAS_HD inline bool reconcileSpeciesFlux(
    R (&flux)[N],R total,R allowance,const R* partial,int cells,int forward,int reverse) noexcept
{
    int carrier=N-1;
    R largest=std::abs(flux[carrier]);
    for(int k=0;k<N-1;++k){
        const R magnitude=std::abs(flux[k]);
        if(magnitude>largest){carrier=k;largest=magnitude;}
    }
    const R original=flux[carrier];
    const R replacement=closeSpeciesTotal(flux,carrier,total);
    const int donor=replacement>0?forward:reverse;
    if(std::abs(replacement-original)<=allowance &&
       (replacement==0 || (donor>=0 && donor<cells && partial[carrier*cells+donor]>0)))
        return true;
    flux[carrier]=original;
    return false;
}

struct PureSpeciesStencil {
    int carrier;
    template<class R> UGKWP_GAS_HD void observeOther(R partial) noexcept {
        if(partial!=R(0))carrier=-1;
    }
    UGKWP_GAS_HD static bool matches(const int* carriers,int a,int b) noexcept {
        return carriers&&b>=0&&carriers[a]>=0&&carriers[a]==carriers[b];
    }
};

template<class R,int N>
UGKWP_GAS_HD inline void projectDiffusiveFlux(
    const R* y,const R (&raw)[N],R rawSum,R* flux) noexcept
{
    int dependent=N-1;
    R largest=y[dependent],corrected[N];
    for(int k=0;k<N;++k){
        if(y[k]>largest){largest=y[k];dependent=k;}
        corrected[k]=std::fma(-y[k],rawSum,raw[k]);
    }
    closeSpeciesTotal(corrected,dependent,R(0));
    for(int k=0;k<N;++k)flux[k]=corrected[k];
}

template<class R,int N>
UGKWP_GAS_HD inline bool projectedDiffusionStep(
    const R (&y)[N],const R (&mobility)[N],const R (&fluxDefect)[N],R length,
    R (&jump)[N]) noexcept
{
    R weightedFlux=0,weight=0,resistance[N];
    for(int k=0;k<N;++k){
        if(!(mobility[k]>R(0)))return false;
        resistance[k]=length/mobility[k];
        weightedFlux+=resistance[k]*fluxDefect[k];
        weight+=resistance[k]*y[k];
    }
    if(!(weight>R(0))||!std::isfinite(weightedFlux)||!std::isfinite(weight))return false;
    const R drift=weightedFlux/weight;
    for(int k=0;k<N;++k)
        jump[k]=resistance[k]*std::fma(-y[k],drift,fluxDefect[k]);
    return true;
}

template<class R>
UGKWP_GAS_HD inline R limitSpeciesDepletion(R y,R change,R alpha) noexcept
{
    return change < -y ? std::min(alpha,-y/change) : alpha;
}

template<class R>
UGKWP_GAS_HD inline R limitSpeciesChange(R y,R change,R alpha) noexcept
{
    if(change > R(1)-y)return std::min(alpha,(R(1)-y)/change);
    return limitSpeciesDepletion(y,change,alpha);
}

template<class R,int N>
UGKWP_GAS_HD inline R limitSpeciesSlope(const R (&centre)[N],int carrier,
    R (&slope)[N],R (&face)[N]) noexcept
{
    closeSpeciesTotal(slope,carrier,R(0));
    R alpha=1;
    for(int k=0;k<N;++k)alpha=limitSpeciesDepletion(centre[k],slope[k],alpha);
    if(alpha<R(1))alpha=std::nextafter(alpha,R(0));
    for(int k=0;k<N;++k)face[k]=std::fma(alpha,slope[k],centre[k]);
    closeSpeciesTotal(face,largestSpecies(face),R(1));
    return alpha;
}

}

#pragma once
#include "GasModel.H"
#include <cmath>
#include <algorithm>

namespace ugkwp {

// N conservative inventories are stored. On each trace, use the largest
// component to close N-1 independent values, preserving small concentrations.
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
    // A constant-index loop avoids spilling an array on a variable subscript.
    for(int k=0;k<N;++k)if(k==carrier)x[k]=value;
    return value;
}

// A vertex of the composition simplex has just one nonzero species.
// This exact test is limited to frozen Euler stages whose stencil is
// unchanged between the Courant sample and the physical face evaluation.
// Tiny partial densities are retained. Opposite gradients cannot cancel
// the evidence that a neighbour contains another species.
struct PureSpeciesStencil {
    int carrier;
    template<class R> UGKWP_GAS_HD void observeOther(R partial) noexcept {
        if(partial!=R(0))carrier=-1;
    }
    UGKWP_GAS_HD static bool matches(const int* carriers,int a,int b) noexcept {
        return carriers&&b>=0&&carriers[a]>=0&&carriers[a]==carriers[b];
    }
};

// The face chooses the correction composition (interpolated in gas, upwind
// for the pore correction velocity). The conservative projection is identical.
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

// Project the gradient onto sum(dY)=0. A single step along that tangent
// limits *all* slopes. The last ulp protects a trace at the simplex boundary.
template<class R,int N>
UGKWP_GAS_HD inline R limitSpeciesSlope(const R (&centre)[N],int carrier,
    R (&slope)[N],R (&face)[N]) noexcept
{
    closeSpeciesTotal(slope,carrier,R(0));
    R alpha=1;
    for(int k=0;k<N;++k){
        const R change=slope[k];
        if(change < -centre[k])alpha=std::min(alpha,-centre[k]/change);
        else if(change>R(1)-centre[k])alpha=std::min(alpha,(R(1)-centre[k])/change);
    }
    if(alpha<R(1))alpha=std::nextafter(alpha,R(0));
    for(int k=0;k<N;++k)face[k]=std::fma(alpha,slope[k],centre[k]);
    closeSpeciesTotal(face,largestSpecies(face),R(1));
    return alpha;
}

}

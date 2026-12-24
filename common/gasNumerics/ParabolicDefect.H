#pragma once

#include <cmath>
#include <limits>
#include <cstddef>

#if defined(__CUDACC__)
# define UGKP_DEFECT_HD __host__ __device__
#else
# define UGKP_DEFECT_HD
#endif

namespace ugkwp { namespace transport {

// Linearised correction of the internal diffusive flux on a frozen FV graph.
// G is the same upper mass conductance used by the explicit step controller.
// Paired face fluxes, never cell-inventory overwrites, publish the correction.
template<class R> struct SpecificIncrement { R q[6]; };
template<class R> struct DefectRate { R internal,other; };
template<class R> struct DefectWeight { R fraction,dtOverMass; };
template<class R> struct DefectView {
    R* edge=nullptr;
    DefectRate<R>* rate=nullptr;
    DefectWeight<R>* weight=nullptr;
    SpecificIncrement<R>* rhs=nullptr;
    SpecificIncrement<R>* a=nullptr;
    SpecificIncrement<R>* b=nullptr;
    int* count=nullptr;
    int* marked=nullptr;
    int* cells=nullptr;
    int gridLimit=0;
};

template<class R> struct DefectScheme {
    // With dt sum G / mass <= 4, A = dt M^-1 L has spectrum in [0,8].
    // Five Chebyshev factors for I + A, roots on [1,9], give
    // |r5| <= 1/T5(5/4) < 1/16. Pairing the final flux multiplies the
    // explicit increment by (1 + A r5)/(1 + A), positive on this interval.
    static constexpr int stages=5;
    UGKP_DEFECT_HD static constexpr R bound() { return R(4); }
    UGKP_DEFECT_HD static constexpr R coefficient(int n) {
        // 1/(5 + 4 cos((2j+1) pi / 10)), ordered to avoid large intermediates.
        return n==0?R(1./(5.+4.*0.95105651629515357212))
             : n==1?R(1./(5.-4.*0.58778525229247312917))
             : n==2?R(1./(5.+4.*0.58778525229247312917))
             : n==3?R(1./(5.-4.*0.95105651629515357212))
             : R(.2);
    }
    // Acoustic and exterior terms stay explicit. Only internal faces may
    // borrow the larger parabolic interval. No change in the user's maxCo.
    UGKP_DEFECT_HD static R courant(R co,R target,R exterior,R internal,R species=R(0)) {
        // No species equation participates in the six-field correction.
        // Its molecular and turbulent fluxes always spend an explicit budget.
        const R acoustic=co+target*(exterior+species);
        const R parabolic=target*(co+exterior+internal/bound());
        return acoustic>parabolic?acoustic:parabolic;
    }
    UGKP_DEFECT_HD static R activeFraction(R internal,R other) {
        if(!(internal>R(0)) || internal+other<=R(1)) return R(0);
        return other>=R(1)?R(1):R(1)-(R(1)-other)/internal;
    }
    UGKP_DEFECT_HD static R faceWeight(R g,R a,R b) {
        return g*(a>b?a:b);
    }
    UGKP_DEFECT_HD static R sweep(R x,R rhs,R action,R coefficient) {
        return x+coefficient*((rhs-x)-action);
    }
};

// Remove the mass already transported at the cell state and separate
// kinetic work from the total energy defect. The reciprocal mass includes
// dt and the physical pore volume. All six equations use this one stencil.
template<class R>
UGKP_DEFECT_HD inline SpecificIncrement<R> specificRhs(
    SpecificIncrement<R> flux,R dm,R x,R y,R z,R energy,R k,R omega,R dtOverMass)
{
    flux.q[0]-=x*dm;flux.q[1]-=y*dm;flux.q[2]-=z*dm;
    flux.q[3]-=dm*energy+x*flux.q[0]+y*flux.q[1]+z*flux.q[2];
    flux.q[4]-=k*dm;flux.q[5]-=omega*dm;
    for(int i=0;i<6;++i)flux.q[i]*=dtOverMass;
    return flux;
}

template<class R>
UGKP_DEFECT_HD inline SpecificIncrement<R> defectFaceFlux(
    const SpecificIncrement<R>& left,const SpecificIncrement<R>& right,R conductance,
    R uxSum,R uySum,R uzSum)
{
    SpecificIncrement<R> f;
    for(int i=0;i<6;++i)f.q[i]=conductance*(left.q[i]-right.q[i]);
    f.q[3]+=R(.5)*(uxSum*f.q[0]+uySum*f.q[1]+uzSum*f.q[2]);
    return f;
}

}} // namespace ugkwp::transport
#undef UGKP_DEFECT_HD

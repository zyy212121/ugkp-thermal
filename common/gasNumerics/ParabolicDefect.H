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
    int* branch=nullptr;
    int* count=nullptr;
    int* marked=nullptr;
    int* cells=nullptr;
    int gridLimit=0;
};

template<class R> struct DefectScheme {
    static constexpr int branches=4;
    UGKP_DEFECT_HD static constexpr int stages(int branch){return 8<<branch;}
    UGKP_DEFECT_HD static constexpr R bound(int branch=branches-1) {
        return branch==0?R(4):branch==1?R(16):branch==2?R(48):R(128);
    }
    UGKP_DEFECT_HD static int branch(R internal) {
        return internal<=bound(0)?0:internal<=bound(1)?1:internal<=bound(2)?2:3;
    }
    static R coefficient(int stage,int which) {
        const int n=stages(which);
        int rank=0;
        for(int size=2;size<=n;size*=2)if(stage&(n/size))rank=size-1-rank;
        const double phase=(2*rank+1)*std::acos(-1.)/(2*n);
        return R(1./(1.+double(bound(which))*(1.+std::cos(phase))));
    }
    UGKP_DEFECT_HD static R courant(R co,R target,R exterior,R internal,R species=R(0)) {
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

}}
#undef UGKP_DEFECT_HD

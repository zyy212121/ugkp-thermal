#pragma once
#include <cmath>

namespace ugkp::gpu {
template<class Real>
struct CompensatedValue {
    Real high{},low{};

    // Add with an error-free sum, then renormalize the two stored parts.
#ifdef __CUDACC__
    __host__ __device__
#endif
    void add(Real term){
        const Real sum=high+term;
        low+=std::fabs(high)>=std::fabs(term)?(high-sum)+term:(term-sum)+high;
        const Real combined=sum+low;
        low=std::fabs(sum)>=std::fabs(low)?(sum-combined)+low:(low-combined)+sum;
        high=combined;
    }

#ifdef __CUDACC__
    __host__ __device__
#endif
    void addProduct(Real left,Real right){
        const Real product=left*right;
        const Real error=std::fma(left,right,-product);
        add(product);
        add(error);
    }
};
}

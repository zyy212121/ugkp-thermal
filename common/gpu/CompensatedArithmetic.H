#pragma once
#include <cmath>

#ifdef __CUDACC__
#define UGKP_COMPENSATED_HD __host__ __device__
#else
#define UGKP_COMPENSATED_HD
#endif

namespace ugkp::gpu {
template<class Real>
struct CompensatedValue {
    Real high{},low{};

    // Add with an error-free sum, then renormalize the two stored parts.
    UGKP_COMPENSATED_HD
    void add(Real term){
        const Real sum=high+term;
        low+=std::fabs(high)>=std::fabs(term)?(high-sum)+term:(term-sum)+high;
        const Real combined=sum+low;
        low=std::fabs(sum)>=std::fabs(low)?(sum-combined)+low:(low-combined)+sum;
        high=combined;
    }

    UGKP_COMPENSATED_HD
    void addProduct(Real left,Real right){
        const Real product=left*right;
        const Real error=std::fma(left,right,-product);
        add(product);
        add(error);
    }

    UGKP_COMPENSATED_HD void add(CompensatedValue other){
        add(other.high);add(other.low);
    }

    UGKP_COMPENSATED_HD void addProduct(Real factor,CompensatedValue other){
        addProduct(factor,other.high);addProduct(factor,other.low);
    }

    UGKP_COMPENSATED_HD CompensatedValue times(Real factor) const{
        CompensatedValue result;result.addProduct(factor,*this);return result;
    }

    UGKP_COMPENSATED_HD CompensatedValue times(CompensatedValue factor) const{
        auto result=times(factor.high);result.addProduct(factor.low,*this);return result;
    }

    UGKP_COMPENSATED_HD CompensatedValue dividedBy(CompensatedValue denominator) const{
        const Real quotient=high/denominator.high;
        if(!std::isfinite(quotient))return {quotient,0};
        auto residual=*this;
        residual.addProduct(-quotient,denominator);
        return CompensatedValue{quotient,0}.shifted(residual.high/denominator.high);
    }

    UGKP_COMPENSATED_HD CompensatedValue shifted(Real term) const{
        auto result=*this;result.add(term);return result;
    }

    UGKP_COMPENSATED_HD CompensatedValue minus(CompensatedValue other) const{
        auto result=*this;result.add(-other.high);result.add(-other.low);return result;
    }

    UGKP_COMPENSATED_HD bool less(CompensatedValue other) const{
        return high<other.high||(high==other.high&&low<other.low);
    }
};

// Non-owning device views. The high array is required for non-empty fields.
template<class Real>
struct CompensatedField {
    Real* high;
    Real* low;
    UGKP_COMPENSATED_HD CompensatedValue<Real> get(int i) const{return {high[i],low?low[i]:Real(0)};}
    UGKP_COMPENSATED_HD void set(int i,CompensatedValue<Real> value) const{
        high[i]=value.high;
        if(low)low[i]=value.low;
    }
};
}
#undef UGKP_COMPENSATED_HD

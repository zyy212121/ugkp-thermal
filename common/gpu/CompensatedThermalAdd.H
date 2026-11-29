#pragma once
#include "CompensatedArithmetic.H"
namespace ugkp::gpu {
template<class Real>
#ifdef __CUDACC__
__host__ __device__
#endif
inline void compensatedThermalAdd(Real& high,Real& low,Real term){
    CompensatedValue<Real> value{high,low};
    value.add(term);
    high=value.high;
    low=value.low;
}
}

#pragma once
#include <cmath>

namespace ugkp { namespace thermal {

struct ShearDetachmentLaw {
    double criticalStress=0,timeScale=0,exponent=1;
    bool valid() const {
        return criticalStress>0 && std::isfinite(criticalStress)
            && timeScale>0 && std::isfinite(timeScale)
            && exponent>0 && std::isfinite(exponent);
    }
};

template<class T>
#if defined(__CUDACC__)
__host__ __device__
#endif
inline T shearPower(T excess,T exponent) {
    return exponent==1 ? excess : exponent==2 ? excess*excess : std::pow(excess,exponent);
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline double shearExposureTime(double tau,const ShearDetachmentLaw& law,double dt) {
    if(law.timeScale<=0 || tau<=law.criticalStress)return 0;
    return dt*shearPower((tau-law.criticalStress)/law.criticalStress,law.exponent);
}

}}

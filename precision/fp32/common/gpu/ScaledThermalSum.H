#ifndef UGKP_SCALED_THERMAL_SUM_H
#define UGKP_SCALED_THERMAL_SUM_H
#include "../GpuPrecisionTypes.H"
#include <cmath>
#include "CompensatedThermalAdd.H"
#ifdef __CUDACC__
#define UGKP_SUM_HD __host__ __device__
#else
#define UGKP_SUM_HD
#endif
namespace ugkp { namespace gpu {


struct ScaledThermalSum {
    GpuReal value=0,correction=0;
    bool populated=false;
    UGKP_SUM_HD void add(GpuReal x){
        compensatedThermalAdd(value,correction,x);
        populated=value!=0||correction!=0;
    }
    UGKP_SUM_HD void product(GpuReal a,GpuReal b){
        const GpuReal rounded=a*b;
        add(rounded);
        add(std::fma(a,b,-rounded));
    }
    UGKP_SUM_HD void product(GpuReal a,GpuReal b,GpuReal c){
        const GpuReal rounded=a*b;
        product(rounded,c);
        product(std::fma(a,b,-rounded),c);
    }
    UGKP_SUM_HD void merge(const ScaledThermalSum& other){add(other.value);add(other.correction);}
    UGKP_SUM_HD bool finite()const{return std::isfinite(value)&&std::isfinite(correction);}
    UGKP_SUM_HD ScaledThermalSum negated()const{auto out=*this;out.value=-value;out.correction=-correction;return out;}
    UGKP_SUM_HD ScaledThermalSum magnitude()const{return value<0||(value==0&&correction<0)?negated():*this;}
    UGKP_SUM_HD ScaledThermalSum multiplied(GpuReal factor)const{
        ScaledThermalSum out;out.product(value,factor);out.product(correction,factor);return out;
    }
    UGKP_SUM_HD bool lessEqual(const ScaledThermalSum& other)const{
        return finite()&&other.finite()&&(value<other.value||(value==other.value&&correction<=other.correction));
    }
    UGKP_SUM_HD GpuReal ratioTo(const ScaledThermalSum& other)const{return native()/other.native();}
    UGKP_SUM_HD GpuReal native()const{return value+correction;}
    UGKP_SUM_HD double binary64()const{return double(value)+double(correction);}
    long double extended()const{return static_cast<long double>(value)+static_cast<long double>(correction);}
};
}}
#undef UGKP_SUM_HD
#endif

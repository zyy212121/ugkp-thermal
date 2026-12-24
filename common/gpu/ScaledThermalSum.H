#ifndef UGKP_SCALED_THERMAL_SUM_H
#define UGKP_SCALED_THERMAL_SUM_H
#include <cmath>
#include "CompensatedThermalAdd.H"
#ifdef __CUDACC__
#define UGKP_SUM_HD __host__ __device__
#else
#define UGKP_SUM_HD
#endif
namespace ugkp { namespace gpu {


struct ScaledThermalSum {
    double value=0,correction=0;int exponent=0;bool populated=false;
    UGKP_SUM_HD void addScaled(double term,int power){
        if(term==0)return;
        if(!populated){exponent=power;populated=true;}
        if(power>exponent){value=ldexp(value,exponent-power);correction=ldexp(correction,exponent-power);exponent=power;}
        compensatedThermalAdd(value,correction,ldexp(term,power-exponent));
        if(value==0&&correction==0){populated=false;exponent=0;return;}
        int shift=0;frexp(fabs(value)>=fabs(correction)?value:correction,&shift);
        value=ldexp(value,-shift);correction=ldexp(correction,-shift);exponent+=shift;
    }
    UGKP_SUM_HD void add(double x){int e=0;const double m=frexp(x,&e);addScaled(m,e);}
    UGKP_SUM_HD void addProductScaled(double a,double b,int power){
        const double high=a*b;
        addScaled(high,power);
        addScaled(std::fma(a,b,-high),power);
    }
    UGKP_SUM_HD void product(double a,double b){
        int ea=0,eb=0;const double ma=frexp(a,&ea),mb=frexp(b,&eb);
        addProductScaled(ma,mb,ea+eb);
    }
    UGKP_SUM_HD void product(double a,double b,double c){
        int ea=0,eb=0,ec=0;const double ma=frexp(a,&ea),mb=frexp(b,&eb),mc=frexp(c,&ec);
        const double high=ma*mb;
        addProductScaled(high,mc,ea+eb+ec);
        addProductScaled(std::fma(ma,mb,-high),mc,ea+eb+ec);
    }
    UGKP_SUM_HD void merge(const ScaledThermalSum& other){if(other.populated){addScaled(other.value,other.exponent);addScaled(other.correction,other.exponent);}}
    UGKP_SUM_HD bool finite()const{return std::isfinite(value)&&std::isfinite(correction);}
    UGKP_SUM_HD ScaledThermalSum negated()const{auto result=*this;result.value=-result.value;result.correction=-result.correction;return result;}
    UGKP_SUM_HD ScaledThermalSum magnitude()const{return value<0||(value==0&&correction<0)?negated():*this;}
    UGKP_SUM_HD ScaledThermalSum multiplied(double factor)const{
        ScaledThermalSum result;if(!populated)return result;
        int power=0;const double mantissa=frexp(factor,&power);
        result.addProductScaled(value,mantissa,exponent+power);
        result.addProductScaled(correction,mantissa,exponent+power);return result;
    }
    UGKP_SUM_HD bool lessEqual(const ScaledThermalSum& other)const{
        if(!finite()||!other.finite())return false;
        auto difference=*this;difference.merge(other.negated());
        return difference.value<0||(difference.value==0&&difference.correction<=0);
    }
    UGKP_SUM_HD double ratioTo(const ScaledThermalSum& denominator)const{
        return ldexp((value+correction)/(denominator.value+denominator.correction),exponent-denominator.exponent);
    }
    UGKP_SUM_HD double native()const{return binary64();}
    UGKP_SUM_HD double binary64()const{return ldexp(value+correction,exponent);}
    long double extended()const{return std::ldexp(static_cast<long double>(value)+static_cast<long double>(correction),exponent);}
};
}}
#undef UGKP_SUM_HD
#endif

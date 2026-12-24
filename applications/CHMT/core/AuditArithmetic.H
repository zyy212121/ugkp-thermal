#ifndef CHMT_CORE_AUDITARITHMETIC_H
#define CHMT_CORE_AUDITARITHMETIC_H
#include "Types.H"
namespace chmt {

template<class Scalar> struct AuditArithmetic {
    CHMT_HD static inline Scalar auditAdd(Scalar a,Scalar b) {
        const Scalar bound=std::numeric_limits<Scalar>::max();
        if(!finite(a)||!finite(b)) {
            if(a!=a||b!=b||(!finite(a)&&!finite(b)&&((a<0)!=(b<0))))return undefinedValue<Scalar>();
            return !finite(a)?a:b;
        }
        if(((a>0&&b>0)||(a<0&&b<0))
            &&(absValue(a)>bound*Scalar(.5)||absValue(b)>bound*Scalar(.5))) {
            const Scalar half=a*Scalar(.5)+b*Scalar(.5);
            if(absValue(half)>bound*Scalar(.5))return a<0
                ?-std::numeric_limits<Scalar>::infinity():std::numeric_limits<Scalar>::infinity();
            return half*Scalar(2);
        }
        return a+b;
    }
    CHMT_HD static inline Scalar auditDifference(Scalar a,Scalar b) { return auditAdd(a,-b); }
    CHMT_HD static inline Scalar auditProduct(Scalar a,Scalar b) {
        if(!finite(a)||!finite(b))return undefinedValue<Scalar>();
        const Scalar aa=absValue(a),bb=absValue(b);
        if(aa<=1||bb<=1)return a*b;
        int ea=0,eb=0,em=0;
        const Scalar ma=std::frexp(aa,&ea),mb=std::frexp(bb,&eb);
        const Scalar mantissa=ma*mb;
        (void)std::frexp(mantissa,&em);
        const int exponent=ea+eb+em;
        if(exponent>std::numeric_limits<Scalar>::max_exponent)
            return ((a<0)!=(b<0))?-std::numeric_limits<Scalar>::infinity():std::numeric_limits<Scalar>::infinity();
        if(exponent==std::numeric_limits<Scalar>::max_exponent) {
            const Scalar result=std::ldexp(mantissa,ea+eb);
            return ((a<0)!=(b<0))?-result:result;
        }
        return a*b;
    }
    CHMT_HD static inline Scalar auditQuotient(Scalar numerator,Scalar denominator) {
        if(numerator!=numerator||denominator!=denominator)return undefinedValue<Scalar>();
        const bool negative=std::copysign(Scalar(1),numerator)!=std::copysign(Scalar(1),denominator);
        const Scalar infinity=std::numeric_limits<Scalar>::infinity();
        if(denominator==0)return numerator==0?undefinedValue<Scalar>():(negative?-infinity:infinity);
        if(!finite(numerator))return !finite(denominator)?undefinedValue<Scalar>():(negative?-infinity:infinity);
        if(!finite(denominator)||numerator==0)return std::copysign(Scalar(0),negative?Scalar(-1):Scalar(1));
        int en=0,ed=0,extra=0;
        const Scalar mn=std::frexp(absValue(numerator),&en),md=std::frexp(absValue(denominator),&ed);
        const Scalar mantissa=std::frexp(mn/md,&extra);
        const int exponent=en-ed+extra;
        const int maximum=std::numeric_limits<Scalar>::max_exponent;
        const Scalar maximumMantissa=std::ldexp(std::numeric_limits<Scalar>::max(),-maximum);
        if(exponent>maximum||(exponent==maximum&&mantissa>maximumMantissa))return negative?-infinity:infinity;
        return numerator/denominator;
    }
    CHMT_HD static inline Scalar auditQuotientProduct(Scalar numerator,Scalar first,Scalar second) {
        const Scalar product=auditProduct(first,second);
        if(finite(product)&&product!=0)return auditQuotient(numerator,product);
        if(!finite(numerator)||!finite(first)||!finite(second)||first==0||second==0)
            return auditQuotient(numerator,product);
        if(numerator==0)return Scalar(0);
        int en=0,ef=0,es=0,extra=0;
        const Scalar mn=std::frexp(absValue(numerator),&en),mf=std::frexp(absValue(first),&ef),ms=std::frexp(absValue(second),&es);
        const Scalar mantissa=std::frexp((mn/mf)/ms,&extra);
        const int exponent=en-ef-es+extra,maximum=std::numeric_limits<Scalar>::max_exponent;
        const bool negative=(numerator<0)!=((first<0)!=(second<0));
        if(exponent>maximum||(exponent==maximum&&mantissa>std::ldexp(std::numeric_limits<Scalar>::max(),-maximum)))
            return negative?-std::numeric_limits<Scalar>::infinity():std::numeric_limits<Scalar>::infinity();
        const Scalar result=std::ldexp(mantissa,exponent);return negative?-result:result;
    }
    CHMT_HD static inline Scalar auditTolerance(Scalar absolute,Scalar relative,Scalar scale) {
        return auditAdd(absolute,auditProduct(relative,scale));
    }
};

template<class Scalar> struct FieldArithmetic {
    CHMT_HD static Scalar add(Scalar a,Scalar b){
        if constexpr(sizeof(Scalar)==sizeof(Real))return AuditArithmetic<Scalar>::auditAdd(a,b);
        return a+b;
    }
    CHMT_HD static Scalar difference(Scalar a,Scalar b){return add(a,-b);}
    CHMT_HD static Scalar product(Scalar a,Scalar b){
        if constexpr(sizeof(Scalar)==sizeof(Real))return AuditArithmetic<Scalar>::auditProduct(a,b);
        return a*b;
    }
    CHMT_HD static Scalar rawTolerance(Scalar a,Scalar r,Scalar scale){
        return add(a,product(r,scale));
    }
    CHMT_HD static Scalar tolerance(Scalar a,Scalar r,Scalar scale,Scalar ulps=Scalar(32)){
        if constexpr(sizeof(Scalar)<sizeof(Real)){
            const Scalar floor=ulps*std::numeric_limits<Scalar>::epsilon();
            if(std::isfinite(r)&&r>=0&&r<floor)r=floor;
        }
        return rawTolerance(a,r,scale);
    }
    CHMT_HD static Scalar absolute(Scalar x){return absValue(x);}
    CHMT_HD static Scalar minimum(Scalar a,Scalar b){return minValue(a,b);}
    CHMT_HD static Scalar maximum(Scalar a,Scalar b){return maxValue(a,b);}
};
using energyArithmetic=FieldArithmetic<EnergyReal>;
}
#endif

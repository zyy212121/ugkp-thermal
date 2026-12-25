#ifndef CHMT_ABLATION_INTERFACECOMPOSITIONARITHMETIC_H
#define CHMT_ABLATION_INTERFACECOMPOSITIONARITHMETIC_H
namespace composition_detail {

    CHMT_HD inline bool productFinite(PhysicalReal a,PhysicalReal b,PhysicalReal& result) {
        if(!finite(a)||!finite(b))return false;
        const PhysicalReal aa=energyArithmetic::absolute(a),bb=energyArithmetic::absolute(b),safe=std::sqrt(std::numeric_limits<PhysicalReal>::max())*PhysicalReal(.5);
        if(aa<=1||bb<=1||(aa<=safe&&bb<=safe)){result=a*b;return true;}

        int ea=0,eb=0,em=0;
        const PhysicalReal mantissa=std::frexp(aa,&ea)*std::frexp(bb,&eb);
        (void)std::frexp(mantissa,&em);
        const int exponent=ea+eb+em;
        if(exponent>std::numeric_limits<PhysicalReal>::max_exponent){result=(a<0)!=(b<0)?-std::numeric_limits<PhysicalReal>::infinity():std::numeric_limits<PhysicalReal>::infinity();return false;}
        const PhysicalReal magnitude=exponent==std::numeric_limits<PhysicalReal>::max_exponent?std::ldexp(mantissa,ea+eb):aa*bb;
        result=(a<0)!=(b<0)?-magnitude:magnitude;return true;
    }

    CHMT_HD inline bool quotientFinite(PhysicalReal a,PhysicalReal b,PhysicalReal& result) {
        if(!finite(a)||!finite(b)||b==0)return false;
        const PhysicalReal aa=energyArithmetic::absolute(a),bb=energyArithmetic::absolute(b),safe=std::sqrt(std::numeric_limits<PhysicalReal>::max())*PhysicalReal(.5);
        if(bb>=1||aa==0||(aa<=safe&&bb>=1/safe)){result=a/b;return true;}
        int ea=0,eb=0,em=0;
        const PhysicalReal mantissa=std::frexp(aa,&ea)/std::frexp(bb,&eb);
        (void)std::frexp(mantissa,&em);
        const int exponent=ea-eb+em;
        if(exponent>std::numeric_limits<PhysicalReal>::max_exponent){result=(a<0)!=(b<0)?-std::numeric_limits<PhysicalReal>::infinity():std::numeric_limits<PhysicalReal>::infinity();return false;}
        const PhysicalReal magnitude=exponent==std::numeric_limits<PhysicalReal>::max_exponent?std::ldexp(mantissa,ea-eb):aa/bb;
        result=(a<0)!=(b<0)?-magnitude:magnitude;return true;
    }

    CHMT_HD inline bool diffusionScale(PhysicalReal pressure,PhysicalReal D,PhysicalReal T,PhysicalReal distance,
    PhysicalReal Rref,PhysicalReal& result) {
        if(D==0){
            result=0;
            return true;
        }
        PhysicalReal denominator=0,rho=0,weighted=0;
        if(productFinite(Rref,T,denominator)&&denominator>0
        &&quotientFinite(pressure,denominator,rho)&&rho>0
        &&productFinite(rho,D,weighted)&&weighted>0
        &&quotientFinite(weighted,distance,result)&&result>0)return true;
        int ep=0,ed=0,et=0,ex=0,er=0;
        PhysicalReal m=std::frexp(pressure,&ep)*std::frexp(D,&ed)
        /(std::frexp(T,&et)*std::frexp(distance,&ex)*std::frexp(Rref,&er));
        int em=0;
        m=std::frexp(m,&em);
        int exponent=ep+ed-et-ex-er+em;
        if(exponent>std::numeric_limits<PhysicalReal>::max_exponent || (exponent==std::numeric_limits<PhysicalReal>::max_exponent && m>std::ldexp(std::numeric_limits<PhysicalReal>::max(),-std::numeric_limits<PhysicalReal>::max_exponent)))return false;
        result=exponent < (std::numeric_limits<PhysicalReal>::min_exponent-std::numeric_limits<PhysicalReal>::digits) ? 0 : std::scalbn(m,exponent);
        return finite(result);
    }

    struct DiffusionState {
        PhysicalReal pressure,T,distance,R,rho=0;
        bool attempted=false,ready=false;
        CHMT_HD DiffusionState(PhysicalReal pressure_,PhysicalReal T_,PhysicalReal distance_,PhysicalReal R_)
            :pressure(pressure_),T(T_),distance(distance_),R(R_){}
        CHMT_HD bool scale(PhysicalReal D,PhysicalReal& result) {
            if(D==0){result=0;return true;}
            if(!attempted){
                attempted=true;PhysicalReal denominator=0;
                ready=productFinite(R,T,denominator)&&denominator>0
                    &&quotientFinite(pressure,denominator,rho)&&rho>0;
            }
            PhysicalReal weighted=0;
            if(ready&&productFinite(rho,D,weighted)&&weighted>0
                &&quotientFinite(weighted,distance,result)&&result>0)return true;
            return diffusionScale(pressure,D,T,distance,R,result);
        }
    };

    CHMT_HD inline bool sumFinite(PhysicalReal a,PhysicalReal b,PhysicalReal& result) {
        const PhysicalReal maximum=std::numeric_limits<PhysicalReal>::max();
        if(!finite(a)||!finite(b))return false;
        if(((a>0&&b>0)||(a<0&&b<0)) && (energyArithmetic::absolute(a)>maximum*PhysicalReal(.5)||energyArithmetic::absolute(b)>maximum*PhysicalReal(.5))){
            PhysicalReal half=a*PhysicalReal(.5)+b*PhysicalReal(.5);
            if(energyArithmetic::absolute(half)>maximum*PhysicalReal(.5)){result=a<0?-std::numeric_limits<PhysicalReal>::infinity():std::numeric_limits<PhysicalReal>::infinity();return false;}
            result=half*2;return true;
        }
        result=a+b;return true;
    }

    CHMT_HD inline bool scaledSum(const PhysicalReal* values,const PhysicalReal* factors,PhysicalReal& result) {
        PhysicalReal direct=0;
        bool represented=true;
        for(int i=0;i<Ns;++i){
            PhysicalReal term=values[i];
            if(factors&&!productFinite(term,factors[i],term)){
                represented=false;
                break;
            }
            if(!sumFinite(direct,term,direct)){
                represented=false;
                break;
            }
        }
        if(represented){
            result=direct;
            return true;
        }
        PhysicalReal scale=0;
        for(int i=0;i<Ns;++i)scale=energyArithmetic::maximum(scale,energyArithmetic::absolute(values[i]));
        if(scale==0){
            result=0;
            return true;
        }
        PhysicalReal sum=0;
        for(int i=0;i<Ns;++i){
            PhysicalReal term=values[i]/scale;
            if(factors&&!productFinite(term,factors[i],term))return false;
            if(!sumFinite(sum,term,sum))return false;
        }
        return productFinite(scale,sum,result);
    }
}
using surfaceEnergyArithmetic=AuditArithmetic<EnergyReal>;
#endif

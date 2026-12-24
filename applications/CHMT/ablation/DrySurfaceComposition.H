#pragma once
#include "core/Types.H"

namespace chmt {
template<class Scalar>
struct DrySurfaceCompositionStep {
    Scalar previous=0,defect=0,lower=0,upper=1;
    int independent=-1;
    bool hasLower=false,hasUpper=false,exhausted=false;

    CHMT_HD bool resolutionLimited() const{
        if constexpr(Ns==2)return exhausted&&lower<upper&&std::nextafter(lower,upper)==upper;
        return false;
    }

    CHMT_HD Scalar advance(Scalar (&current)[Ns],const Scalar (&closed)[Ns],Scalar relaxation,bool acceptedFlux){
        if(acceptedFlux)return 0;
        Scalar change=0;
        for(int s=0;s<Ns;++s)change=maxValue(change,absValue(closed[s]-current[s]));
        if constexpr(Ns==2){
            const bool first=independent<0;
            if(first)independent=current[1]<=current[0]?1:0;
            const int j=independent;
            const Scalar u=current[j],f=closed[j]-u;
            Scalar fraction=relaxation;
            if(!first&&f!=defect){
                const Scalar value=(previous-u)/(f-defect);
                if(value>0&&finite(value))fraction=minValue(Scalar(1),value);
            }
            previous=u;defect=f;
            if(f>0){lower=u;hasLower=true;}
            if(f<0){upper=u;hasUpper=true;}
            Scalar next=fraction==1?closed[j]:std::fma(fraction,f,u);
            if(next==u&&f!=0)next=std::nextafter(u,closed[j]);
            if(hasLower&&hasUpper&&f!=0&&!(next>lower&&next<upper)){
                next=lower+(upper-lower)/Scalar(2);
                exhausted=!(next>lower&&next<upper);
            }
            current[j]=next;
            current[1-j]=Scalar(1)-next;
        }else if constexpr(Ns==1){
            current[0]=closed[0];
        }else{
            // Use one step for the whole simplex. The previous largest residual
            // gives a scalar secant prediction without an N by N Jacobian. Only
            // accelerate a contracting direction and never extrapolate the trace.
            Scalar fraction=relaxation;
            if(independent>=0){
                const Scalar u=current[independent],f=closed[independent]-u;
                if(f!=defect){
                    const Scalar value=(previous-u)/(f-defect);
                    if(finite(value)&&value>fraction)fraction=minValue(Scalar(1),value);
                }
            }
            independent=0;
            for(int s=1;s<Ns;++s)
                if(absValue(closed[s]-current[s])>absValue(closed[independent]-current[independent]))
                    independent=s;
            previous=current[independent];defect=closed[independent]-previous;
            // Adjacent floating point endpoints can have no representable
            // midpoint. Retry the full admissible vector, keeping the original
            // residual for the convergence test. Do not clip species separately.
            bool moved=false;
            for(int s=0;s<Ns;++s){
                const Scalar u=current[s],d=closed[s]-u;
                const Scalar next=fraction==1?closed[s]:std::fma(fraction,d,u);
                moved=moved||next!=u;
                current[s]=next;
            }
            if(!moved&&change>0)
                for(int s=0;s<Ns;++s)current[s]=closed[s];
        }
        return change;
    }
};
}

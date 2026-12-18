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
        }else{
            for(int s=0;s<Ns;++s)
                current[s]=relaxation==Scalar(.5)?Scalar(.5)*(current[s]+closed[s])
                    :(Scalar(1)-relaxation)*current[s]+relaxation*closed[s];
        }
        return change;
    }
};
}

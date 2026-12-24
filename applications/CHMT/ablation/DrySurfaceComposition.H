#pragma once
#include "../core/Types.H"
#include "../../../common/gasTransport/SpeciesBalance.H"

namespace chmt {
template<class Scalar,int N=Ns>
struct DrySurfaceCompositionStep {
    Scalar previous=0,defect=0,lower=0,upper=1;
    Scalar last[N>2?N:1]{},weight=0;
    int independent=-1;
    bool hasLower=false,hasUpper=false,exhausted=false;

    CHMT_HD bool resolutionLimited() const{
        if constexpr(N==2)return exhausted&&lower<upper&&std::nextafter(lower,upper)==upper;
        return N>2&&exhausted;
    }

    CHMT_HD Scalar advance(Scalar (&current)[N],const Scalar (&closed)[N],Scalar relaxation,bool acceptedFlux){
        if(acceptedFlux)return 0;
        Scalar change=0;
        for(int s=0;s<N;++s)change=maxValue(change,absValue(closed[s]-current[s]));
        if constexpr(N==2){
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
        }else if constexpr(N==1){
            current[0]=closed[0];
        }else{
            // Vector Aitken relaxation along the admissible trace segment.
            // A coupled suction response can oscillate more strongly than
            // the initial relaxation damps. Let the secant decrease as well
            // as increase the step. No per-species clipping or dense solve.
            Scalar top=0,bottom=0;
            bool cycle=weight==1&&change>0;
            for(int s=0;s<N;++s){
                const Scalar r=closed[s]-current[s],d=r-last[s];
                top=std::fma(last[s],d,top);
                bottom=std::fma(d,d,bottom);
                cycle=cycle&&r==-last[s]&&std::nextafter(current[s],closed[s])==closed[s];
                last[s]=r;
            }
            // Both adjacent vectors were evaluated and map back to each
            // other. Report the unmodified residual of the better endpoint.
            if(cycle){exhausted=true;return change;}
            Scalar fraction=relaxation;
            if(top<0&&bottom>0&&weight>0){
                const Scalar estimate=-weight*top/bottom;
                if(estimate>0&&finite(estimate))fraction=minValue(Scalar(1),estimate);
            }
            bool moved=false;
            for(int s=0;s<N;++s){
                const Scalar u=current[s];
                const Scalar next=fraction==1?closed[s]:std::fma(fraction,last[s],u);
                moved=moved||next!=u;
                current[s]=next;
            }
            if(!moved&&change>0){
                for(int s=0;s<N;++s)current[s]=closed[s];
                fraction=1;
            }
            if(fraction<1)
                ugkwp::closeSpeciesTotal(current,ugkwp::largestSpecies(current),Scalar(1));
            weight=fraction;
        }
        return change;
    }
};
}

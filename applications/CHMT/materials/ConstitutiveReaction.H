#pragma once
#include "materials/ReactionStepControl.H"
#include <limits>

// A material point owns one extensive inventory, independent of its enclosing
// mesh, the number of integration tetrahedra, and the mechanical solver.
// The nonlinear caller supplies a trial state, never a second time increment.
namespace chmt::constitutive {
template<class Number>
CHMT_HD inline Number limited(Number value,Number lower,Number upper){
    return minValue(maxValue(value,lower),upper);
}

static constexpr int components=Nc+Ns+Nr;
struct Amount {
    PhysicalReal value[components]{};
    CHMT_HD PhysicalReal& operator[](int i){return value[i];}
    CHMT_HD PhysicalReal operator[](int i)const{return value[i];}
};
CHMT_HD inline SolidQ inventory(const Amount& mass){
    SolidQ q;
    for(int c=0;c<Nc;++c)q.condensed[c]=PhysicalReal(mass[c]);
    for(int s=0;s<Ns;++s)q.pore[s]=PhysicalReal(mass[Nc+s]);
    for(int r=0;r<Nr;++r)q.progress[r]=PhysicalReal(mass[Nc+Ns+r]);
    return q;
}

CHMT_HD inline PhysicalReal residualRatio(PhysicalReal residual,PhysicalReal a,PhysicalReal b,PhysicalReal amount,const Tolerances& tolerance){
    const PhysicalReal scale=maxValue(absValue(a),absValue(b));
    const PhysicalReal roundoff=8*std::numeric_limits<PhysicalReal>::epsilon()*absValue(amount);
    const PhysicalReal allowed=tolerance.absoluteMass+tolerance.relativeMass*scale+roundoff;
    return residual==0?0:absValue(residual)/maxValue(allowed,std::numeric_limits<PhysicalReal>::min());
}

CHMT_HD inline void applyExtent(Amount& mass,const Reaction& reaction,int r,PhysicalReal extent){
    for(int c=0;c<Nc;++c)mass[c]+=extent*reaction.condensedNu[c];
    for(int s=0;s<Ns;++s)mass[Nc+s]+=extent*reaction.gasNu[s];
    mass[Nc+Ns+r]+=extent;
}

CHMT_HD inline bool updateReactions(Amount& mass,PhysicalReal* extents,PhysicalReal volume,PhysicalReal T,
    const PhysicsConfig& p,PhysicalReal dt,PhysicalReal& residual){
    for(int r=0;r<p.nReactions;++r){
        const auto& reaction=p.reactions[r];PhysicalReal& extent=extents[r];
        const auto q=inventory(mass);
        const PhysicalReal rate=reactionRate<false>(reaction,q.condensed,PhysicalReal(volume),T);
        PhysicalReal derivative=0,lower=-extent,upper=std::numeric_limits<PhysicalReal>::max(),scale=0;
        for(int c=0;c<Nc;++c)derivative+=reaction.condensedNu[c]
            *reactionMassDerivative(reaction,c,q,PhysicalReal(volume),T,PhysicalReal(rate));
        for(int k=0;k<Nc+Ns;++k){
            const PhysicalReal nu=k<Nc?reaction.condensedNu[k]:reaction.gasNu[k-Nc];
            if(nu<0)upper=minValue(upper,maxValue(PhysicalReal(0),mass[k])/(-nu));
            if(nu>0)lower=maxValue(lower,-maxValue(PhysicalReal(0),mass[k])/nu);
            if(nu!=0)scale=maxValue(scale,absValue(mass[k]/nu));
        }
        const PhysicalReal desired=dt*rate,defect=desired-extent;
        if(!finite(desired)||rate<0||!finite(derivative)){
            return false;
        }
        const PhysicalReal admissible=limited(defect,lower,upper);
        residual=maxValue(residual,residualRatio(admissible,desired,extent,scale,p.tolerances));
        const PhysicalReal delta=limited(defect/(PhysicalReal(1)+dt*maxValue(PhysicalReal(0),-derivative)),lower,upper);
        extent+=delta;
        applyExtent(mass,reaction,r,delta);
    }
    return true;
}
}

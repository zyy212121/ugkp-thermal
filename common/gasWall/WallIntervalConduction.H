#pragma once
#include "WallThermalTransportPrecision.H"
#include "WallTemperatureCoordinate.H"
#include "WallIntervalMobility.H"

namespace ugkwp { namespace gaswall { namespace detail {

// Divided difference of the sensible enthalpy polynomial, including the
// equal-temperature limit. Horner evaluation needs neither T^4 nor a
// subtraction of two nearly equal endpoint enthalpies.
template<class R,class T>
UGKWP_GAS_HD inline WallPair<R> wallNasaMeanCp(const T* c,WallPair<R> a,WallPair<R> b){
    auto coefficient=WallPair<R>{R(c[4]),0}.dividedBy({R(5),0});
    auto mean=coefficient;
    for(int i=3;i>=0;--i){
        coefficient=coefficient.times(a);
        coefficient.add(WallPair<R>{R(c[i]),0}.dividedBy({R(i+1),0}));
        mean=mean.times(b);
        mean.add(coefficient);
    }
    return mean;
}

template<class R,int N,class T>
UGKWP_GAS_HD inline WallPair<R> wallSpeciesMeanCp(int j,
    const SpeciesThermoView<T,N>& thermo,WallPair<R> a,WallPair<R> b,WallPair<R> jump){
    const auto& sp=thermo.species[j];
    const T* c=thermo.coefficients+sp.coefficientOffset;
    if(sp.model==SpeciesThermoModel::LinearCp){
        auto middle=a;
        middle.add(jump.times(R(.5)));
        return middle.times(R(c[1])).shifted(R(c[0]));
    }

    const WallPair<R> mid{R(sp.midTemperature),0};
    const bool highA=mid.less(a),highB=mid.less(b);
    const auto gasR=WallPair<R>{universalGasConstant<R>(),0}.dividedBy({R(sp.molarMass),0});
    if(highA==highB)return gasR.times(wallNasaMeanCp(c+(highA?7:0),a,b));

    // NASA tables may have an enthalpy jump at the segment boundary.
    // Difference the coefficients before evaluating the jump at Tmid.
    WallPair<R> branch{};
    for(int i=4;i>=0;--i){
        branch=branch.times(mid);
        const auto dc=WallPair<R>{R(c[i+7]),0}.minus({R(c[i]),0});
        branch.add(dc.dividedBy({R(i+1),0}));
    }
    branch=branch.times(mid);
    branch.add(WallPair<R>{R(c[12]),0}.minus({R(c[5]),0}));
    auto integral=wallNasaMeanCp(c+(highA?7:0),a,mid).times(mid.minus(a));
    integral.add(wallNasaMeanCp(c+(highB?7:0),mid,b).times(b.minus(mid)));
    integral.add(highB?branch:branch.times(R(-1)));
    return gasR.times(integral.dividedBy(jump));
}

template<class R> struct WallIntervalConduction {
    WallPair<R> heat;
    R conductivity,leftMobility,rightMobility;
};

template<class R,int N,class T>
UGKWP_GAS_HD inline R wallLinearCp(int j,const SpeciesThermoView<T,N>& thermo,R t){
    const T* c=thermo.coefficients+thermo.species[j].coefficientOffset;
    return R(c[0])+R(c[1])*t;
}

template<bool LinearIntegral=false,class R,int N,class T,class Point>
UGKWP_GAS_HD inline WallIntervalConduction<R> wallIntervalConduction(
    const WallInput<R,N,T>& in,const WallModelConfig<R>& cfg,
    WallTemperatureCoordinate<R> coordinate,const Point& a,const Point& b,
    R ya,R yb,R length){
    using Pair=WallPair<R>;
    const auto width=yb>ya?Pair{yb,0}.minus({ya,0}):Pair{length,0};
    const R departureA=coordinate.slope!=0?a.temperatureDeparture:a.theta;
    const R departureB=coordinate.slope!=0?b.temperatureDeparture:b.theta;
    const auto departureJump=Pair{departureB,0}.minus({departureA,0});
    auto jump=width.times(coordinate.slope);
    jump.add(departureJump);
    const auto grad=jump.dividedBy(width);
    const bool fromPr=in.model.molecularPrandtl>0;

    // For a prescribed Fourier conductivity, molecular mobility times the
    // secant heat capacity is k. Without eddy transport both endpoints also
    // have the same mobility, so its absolute scale cancels in stress work.
    if(!fromPr && a.nut==0 && b.nut==0){
        const R k=in.model.conductivity;
        return {grad.times(-k),k,k,k};
    }

    const Pair temperatureA{a.T,a.temperatureLow},temperatureB{b.T,b.temperatureLow};
    Pair cp{};
    if constexpr(LinearIntegral){
        const R t=(a.T+b.T)*R(.5);
        for(int j=0;j<N;++j)cp.high+=(a.Y[j]+b.Y[j])*R(.5)*wallLinearCp(j,in.model.thermo,t);
    }else for(int j=0;j<N;++j){
        const auto y=Pair{a.Y[j],0}.shifted(b.Y[j]).times(R(.5));
        cp.add(wallSpeciesMeanCp(j,in.model.thermo,temperatureA,temperatureB,jump).times(y));
    }

    if constexpr(LinearIntegral){
        const R left=(fromPr?a.mu/wallMolecularPrandtl(in,a.Y):in.model.conductivity/cp.high)+a.rho*a.nut/cfg.turbulentPrandtl;
        const R right=(fromPr?b.mu/wallMolecularPrandtl(in,b.Y):in.model.conductivity/cp.high)+b.rho*b.nut/cfg.turbulentPrandtl;
        const R k=transportConductance(left,right)*cp.high;
        return {grad.times(-k),k,left,right};
    }
    Pair ma{},mb{};
    if(fromPr){
        const auto& model=in.model.molecularViscosity;
        ma=Pair{a.mu,a.muLow}
           .dividedBy(wallPairPrandtl<N>(model,in.model.molecularPrandtl,a.Y));
        mb=Pair{b.mu,b.muLow}
           .dividedBy(wallPairPrandtl<N>(model,in.model.molecularPrandtl,b.Y));
    }else if(cp.high!=0){
        ma=mb=Pair{in.model.conductivity,0}.dividedBy(cp);
    }
    ma.add(Pair{a.rho,0}.times(a.nut).dividedBy({cfg.turbulentPrandtl,0}));
    mb.add(Pair{b.rho,0}.times(b.nut).dividedBy({cfg.turbulentPrandtl,0}));
    const auto k=wallPairLogMean(ma,mb).times(cp);
    return {Pair{-k.high,-k.low}.times(grad),k.high,ma.high,mb.high};
}

}}}

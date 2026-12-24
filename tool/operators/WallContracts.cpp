// Check the public wall response against its defining integrals. The oracle
// uses long double, independent bisection, and Simpson quadrature. It never
// calls any of the private wall solver functions.
#include "GpuPrecisionTypes.H"
#include "gasNumerics/CompressibleWallFunction.H"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using Wall = CompressibleWallFunction;
using R = GpuReal;
using L = long double;
static constexpr L eps=std::numeric_limits<R>::epsilon();
static constexpr R tolerance=R(32)*GPU_REAL_EPSILON;
static void test(bool pass, const char* what) {
    if (!pass) throw std::runtime_error(what);
}

template<class F> static L bisect(L left, L right, F value) {
    for (int i=0; i<80; ++i) {
        const L mid=(left+right)/2;
        if(value(mid)>0) right=mid; else left=mid;
    }
    return (left+right)/2;
}

template<class F> static L integral(L left, L right, F value) {
    constexpr int n=16384;
    const L dx=(right-left)/n;
    L sum=value(left)+value(right);
    for(int j=1;j<n;++j)sum+=(j%2?4:2)*value(left+dx*j);
    return sum*dx/3;
}

static void checkProfile(const Wall::Input& in, const Wall::Result& out) {
    const auto close=[](L value,L reference,const char* name) {
        const L delta=std::abs(value-reference)/std::max(1.L,std::abs(reference));
        if(delta>1024*eps)std::cerr<<name<<": "<<value<<" vs "<<reference
            <<" scaled difference "<<delta/eps<<" eps\n";
        test(delta<=1024*eps,name);
    };
    const L y=out.momentum.yPlus, tau=out.momentum.uTau;
    const L v=in.slipSpeed/tau, pr=L(in.viscosity)*in.cp/in.conductivity;
    const L thermalY=in.thermalYPlus, t=in.cellTemperature, tw=out.wallTemperature;
    const L beta=tau*tau/in.cp, k=in.kappa, E=in.E;
    const auto remainder=[&](L u) {
        const L x=k*u;
        return (std::expm1(x)-x-x*x/2-x*x*x/6)/E;
    };
    const auto moment=[&](L u) {
        const L x=k*u;
        return u*(1+k*(std::expm1(x)-x-x*x/2)/E);
    };
    const L transition=bisect(0,thermalY,[&](L u){return u+remainder(u)-thermalY;});
    const L inner=std::min(v,transition);
    L resistance=pr*y, recovery=beta*pr*integral(0,inner,moment);
    if(v<=transition) {
        close(y,v+remainder(v),"molecular distance");
    } else {
        const L transformed=bisect(transition,140,[&](L z){return v+remainder(z)-y;});
        const L ratio=(transformed-transition)/(v-transition);
        const L start=in.turbulentPrandtl/pr;
        // Integrate in log(y+) for the long logarithmic tail.
        const L outer=integral(std::log(thermalY),std::log(y),[&](L logY) {
            const L coordinate=std::exp(logY);
            return in.turbulentPrandtl*coordinate/(start+ratio*(k*coordinate-start));
        });
        resistance=pr*thermalY+outer;
        recovery+=beta*(v+transition)*outer/2;
        const L drive=in.prescribedWallTemperature?t-tw+recovery:0;
        const L velocity=integral(transition,v,[&](L u) {
            const L fraction=(v-u)/(v-transition);
            const L local=t+outer*fraction*(beta*(v+u)/2-drive/resistance);
            return std::sqrt(tw/local);
        });
        close(transformed,transition+velocity,"transformed velocity");
    }
    close(out.recoveryRise,recovery,"recovery");
    close(out.thermal.conductivity,in.conductivity*pr*y/resistance,"conductivity");
    if(in.prescribedWallTemperature) {
        close(tw,in.wallTemperature,"prescribed temperature");
        close(out.thermal.heatFlux,out.thermal.conductivity*L(in.inverseDistance)*(t-tw+recovery),"wall heat");
    } else {
        close(tw,t+recovery,"adiabatic recovery");
        test(out.thermal.heatFlux==0,"adiabatic leakage");
    }
}

int main() {
    std::mt19937_64 rng(49028);
    std::uniform_real_distribution<double> sample(0,1);
    const auto logSample=[&](double lo,double hi){
        return R(std::exp(std::log(lo)+sample(rng)*std::log(hi/lo)));
    };
    unsigned full=0, molecular=0, outer=0;
    for(int i=0;i<100000;++i) {
        const R u=logSample(.02,5300),mu=logSample(1.5e-5,1.8e-4),cp=logSample(900,4500);
        const R pr=logSample(.6,1.25),pt=logSample(.7,1.1);
        Wall::Input in{u,logSample(30,1.e6),logSample(.006,12),mu,mu*cp/pr,cp,pt,
            R(.41),R(9.8),logSample(280,1800),logSample(170,4100),
            ugkpwall::jayatillekeThermalYPlus(pr/pt),bool(i&1)};
        if(i==0) {
            // At this Mach number the density residual at the transition
            // is positive while admissible outer solutions still exist.
            in={R(4853.266),R(3315.834),R(8.433075),R(.00011651618),R(.10536772),
                R(1113.368),R(.713771),R(.41),R(9.8),R(286),R(227.6064),R(9.92734),false};
        }
        const auto out=Wall::evaluate(in,64,tolerance);
        test(out.thermal.valid && out.momentum.uTau>0,"valid state");
        test(std::abs(out.residual)<=tolerance,"residual");
        test(out.wallTemperature>0 && out.recoveryRise>=0,"thermal state");
        if(out.momentum.yPlus<in.thermalYPlus)++molecular;else ++outer;
        if(i<96) {checkProfile(in,out);++full;}
        if(i<2) {
            in.slipSpeed=0;
            const auto atRest=Wall::evaluate(in,64,tolerance);
            test(atRest.thermal.valid && atRest.momentum.uTau==0,"zero slip");
            in.viscosity=0;
            test(!Wall::evaluate(in,64,tolerance).thermal.valid,"invalid input");
        }
    }
    test(molecular>0 && outer>0,"wall branches");
    std::cout<<"wall fp="<<8*sizeof(R)<<" molecular="<<molecular<<" outer="<<outer
        <<" profiles="<<full<<" PASS\n";
}

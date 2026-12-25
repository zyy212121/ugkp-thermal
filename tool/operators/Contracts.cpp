#include "GpuPrecisionTypes.H"
#include "BoundaryInjectionSampling.H"
#include "ParticleSamplingHistory.H"
#include "../applications/CHMT/ablation/DrySurfaceComposition.H"
#include "../applications/CHMT/materials/dry/PoreTransport.H"
#include "../applications/CHMT/materials/CondensedPacking.H"
#include "gasBoundary/Wire.H"
#include "DiagnosticsHost.H"
#include <array>
#include <vector>
#include "gasNumerics/TransportStability.H"
#include "gasNumerics/RiemannGasFlux.cuh"
#include "gasNumerics/ParabolicDefect.H"
#include "gasNumerics/GpuSstAlgebra.cuh"
#include "gasNumerics/GasWindowStep.H"
#include "gasNumerics/GpuLesAlgebra.cuh"
#include "gasNumerics/OpenFoamViscousFlux.cuh"
#include "GpuPairedParticleHeat.H"
#include "gpu/GpuCouplingMath.H"
#include "gpu/SpecularReflection.H"
#include "gpu/ThermalFieldOperators.H"
#include "gpu/SolidThermalMath.H"
#include "ParticleCaloricHeatResponse.H"
#include "GpuParticleThermalConsumers.H"
#include "wall/ParticleContactBudget.H"
#include "wall/ParticleSpreadEligibility.H"
#include "wall/GpuOwnerWallHeat.H"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>

using R=GpuReal;
using L=long double;
constexpr L eps=std::numeric_limits<R>::epsilon();
static unsigned long long checks=0;
static void check(bool ok, const char* name, int line) {
    ++checks;
    if (!ok) {
        std::cerr<<"failed at "<<line<<" "<<name<<std::endl;
        std::exit(1);
    }
}
#define CHECK(x) check(bool(x), #x, __LINE__)
static L relative(L x,L y) {
    return std::abs(x-y)/std::max({std::abs(x),std::abs(y),L(1e-30)});
}

static void thermalSolid() {
    using namespace ugkp::gpu;
    const R knots[]={300,420,560,880},rho[]={1800,1560,1280,640},cp[]={1200,1320,1460,1780};
    ThermalPropertyDeviceTable tables[]={
        {false,false,false,0,4,knots,rho},{false,false,false,0,4,knots,cp},
        {true,false,false,R(.3)},{true,false,false,R(.95)}};
    const auto fields=ThermalCapacity|ThermalConductivity|ThermalEnergy
                    |ThermalEmissivity|ThermalTemperatureChange;
    for(R from:{R(300),R(404),R(560),R(644),R(880)})
    for(R to:{R(300),R(438),R(560),R(644),R(880)}){
        const auto result=thermalProperties(tables,knots,4,{to,from,fields,from});
        CHECK(result.status.error==ThermalPropertyError::None);
        CHECK(result.temperatureChanged==(to!=from));
        const auto product=[](L x) {return (2400-2*x)*(900+x);};
        const L secant=(product(from)+4*product((L(from)+L(to))/2)+product(to))/6;
        CHECK(relative(result.capacity,secant)<6*eps);
        CHECK(relative(result.energy,secant*(L(to)-L(from)))<6*eps);
        CHECK(result.conductivity==R(.3) && result.emissivity==R(.95));
        CHECK(relative(result.relativeChange,std::abs(L(to)-L(from))/std::max(to,from))<2*eps);
    }
    CHECK(thermalScalarInterpolation({1,9,R(.25),0},false)==R(7));
    CHECK(thermalScalarInterpolation({1,9,R(.25),0},true)==R(1)/(R(.75)+R(.25)/R(9)));
    CHECK(thermalScalarInterpolation({5,2,R(.25),2},true)==R(5));
}

static void relaxation() {
    const R tiny=R(eps*.125L);
    CHECK(ugkwp::relaxationFraction(tiny)>0);
    CHECK(ugkwp::relaxationFraction(R(0))==0);
    for(R a : {R(1e-18),R(.1),R(1),R(1e18),R(1e22)})
    for(R b : {R(1e-18),R(.3),R(1),R(1e18),R(1e22)})
    for(R dt : {R(1e-16),tiny,R(.01),R(1),R(80)}) {
        const L share=L(a)/(L(a)+L(b));
        const L exact=L(b)*share*(-std::expm1(-L(dt)/share))*L(820);
        const R heat=gpuFiniteCapacityHeatExchange(a,b,R(1120),R(300),R(1),dt);
        CHECK(std::isfinite(heat) && heat>0 && relative(heat,exact)<8*eps);
        CHECK(gpuFiniteCapacityHeatExchange(a,b,R(300),R(1120),R(1),dt)==-heat);
        const R fraction=ugkwp::relaxationFraction(dt);
        const R beta=ugkwp::pairedHeatBathFraction(fraction,b,a);
        CHECK(beta>=0 && beta<=1);
        const L viaPaired=L(b)*L(fraction)*L(beta)*L(820);
        CHECK(relative(viaPaired,exact)<16*eps+2*std::numeric_limits<R>::denorm_min()/share);
    }
    CHECK(gpuFiniteCapacityHeatExchange(R(0),R(1),R(800),R(200),R(1),1)==0);
    CHECK(gpuFiniteCapacityHeatExchange(R(1),R(1),R(800),R(200),R(1),-1)==0);
    const auto reflection=ugkp::gpu::specularReflection(
        {{{1,0,0}},{{-1,0,0}},{{0,1,0}},{{0,-1,0}}},{1,1,1,1},{1,0,0});
    CHECK(reflection.size()==4 && reflection[1].size()==1);
    CHECK(reflection[1][0].donor==0 && reflection[1][0].weight==1);
}

static void policy() {
    const R gamma=R(1.4),pressure=R(347180.75),density=R(1.025);
    const L sound=std::sqrt(L(gamma)*pressure/density);
    CHECK(relative(ugkpriemann::perfectGasSoundSpeed(gamma,pressure,density),sound)<3*eps);

    CHECK(ugkwp::courantRefreshDue(0,1));
    CHECK(!ugkwp::courantRefreshDue(0,10));
    CHECK(ugkwp::courantRefreshDue(-1,10));
    CHECK(ugkwp::courantRefreshDue(10,10));
    using namespace ugkwp::transport;
    using ugkwp::gaswall::WallFamily;
    for(auto family:{WallFamily::LowRe,WallFamily::WallFunction,WallFamily::BoundaryLayer,
                     WallFamily::CompressibleWallFunction})
    for (bool ode:{false,true})
    for (int mask=0;mask<8;++mask) {
        const Regime r{bool(mask&1),family,bool(mask&2),mask&4?1:37,ode};
        const bool volume=family!=WallFamily::BoundaryLayer || ode;
        Policy p{};
        CHECK(!r.resolve(.45,r.defaultDiffusionNumber(),r.donorSupported(),p));
        CHECK(p.limitSstOutflow==(volume&&r.sst));
        CHECK((p.diffusionWeight>0)==(volume&&mask==7));
        CHECK(r.correctionSupported()==(volume && r.sst && (!r.adaptive || r.refresh==1)));
        CHECK(!r.resolve(.3,0.,0,p));
        CHECK(!p.limitSstOutflow && p.diffusionWeight==0.);
        CHECK(bool(r.resolve(.3,1.,0,p))==!r.diffusionSupported());
        CHECK(bool(r.resolve(.3,0.,1,p))==!r.donorSupported());
        CHECK(r.resolve(.3,0.,-1,p));
        CHECK(r.resolve(.3,-.1,0,p));
        CHECK(r.resolve(.3,std::numeric_limits<double>::quiet_NaN(),0,p));
    }
    const int families[]={0,1,2};
    struct Selection {int nInternalFaces;const int* sstBoundaryTreatment;};
    const Selection mixed{19,families};
    CHECK(ugkwp::gaswall::faceTreatment(mixed,19)==WallFamily::LowRe);
    CHECK(ugkwp::gaswall::algebraicFace(mixed,20));
    CHECK(ugkwp::gaswall::faceTreatment(mixed,21)==WallFamily::BoundaryLayer);
    CHECK(!ugkwp::gaswall::algebraicFace(mixed,21));
}

static void viscousTransfer()
{
    using namespace ugkptransport;
    using V=Vector3T<R>;
    // Diffusion of an SST scalar must not export it from a local minimum.
    for(R jump:{R(-1),R(0),R(1)}) for(R transverse:{R(-4),R(-1),R(0),R(1),R(4)}) {
        const SnGradGeometryT<R> geom{R(2),V{0,1,0}};
        const SnGradGeometryT<R> reversed{R(2),V{0,-1,0}};
        const V grad{0,transverse,0};
        const R a=R(2),b=a+jump;
        const R raw=correctedSnGrad(a,b,grad,grad,R(.25),geom);
        const R bounded=correctedSnGrad(a,b,grad,grad,R(.25),geom,true);
        CHECK(raw==R(2)*jump+transverse);
        CHECK(bounded==-correctedSnGrad(b,a,grad,grad,R(.75),reversed,true));
        CHECK(bounded*jump>=0 && std::abs(bounded)<=R(4)*std::abs(jump));
        CHECK(std::abs(transverse)>R(2)*std::abs(jump) || bounded==raw);
    }
    std::mt19937 rng(714);
    std::uniform_real_distribution<R> uniform(-1,1);
    auto sample=[&](){return uniform(rng);};
    auto vector=[&](){return V{sample(),sample(),sample()};};
    auto aligned=[](const V& u,const V& v){return u.x==v.x && u.y==v.y && u.z==v.z;};
    auto product=[](const V& u,const V& v){return L(u.x)*v.x+L(u.y)*v.y+L(u.z)*v.z;};
    for(int i=0;i<20000;++i) {
        const R deficit=std::exp(R(14)*sample());
        const R base=i%4==0?0:std::exp(R(14)*sample());
        const R curve=i%4==1?0:i%4==0?deficit:std::exp(R(14)*sample());
        const R t=viscousBlend(-deficit,base,curve);
        CHECK(viscousBlend(deficit,base,curve)==0);
        const L linear=L(base)+deficit+curve;
        const L delta=L(base)+deficit-curve;
        const L exact=2*L(deficit)/(linear+std::sqrt(delta*delta+4*L(base)*curve));
        const L margin=t*(L(base)+(1-L(t))*curve)-(1-L(t))*deficit;
        CHECK(t>0 && t<=1 && t<=(1+8*eps)*deficit/(L(base)+deficit));
        CHECK(std::abs(margin)<=32*eps*deficit);
        CHECK(std::abs(t-exact)<=4*std::sqrt(eps)*exact);
    }
    int changed=0,untouched=0;
    for(int i=0;i<60000;++i) {
        const R mu=i%4==0?0:std::exp(R(5)*sample());
        const R lambda=i%4==1?0:std::exp(R(5)*sample());
        const R delta=std::exp(R(3)*sample()),u=std::exp(R(5)*sample());
        const R low=R(1),cv=R(700);
        const auto v=vector();
        const auto normal=scale(v,R(1)/std::sqrt(dot(v,v)));
        const auto left=scale(vector(),u),right=scale(vector(),u);
        const auto face=linearInterpolate(left,right,(sample()+1)*R(.5));
        const R ti=low+(i%8==0?0:std::exp(R(6)*sample()));
        const R tj=low+(i%8==5?0:std::exp(R(6)*sample()));
        const V stress=scale(vector(),mu*delta*u*R(4));
        const R power=dot(face,stress),sn=delta*(tj-ti+sample()*R(20));
        V forward=stress,reverse=scale(stress,R(-1));
        R w=power,q=sn,wr=-power,qr=-sn;
        const R t=limitViscousTransfer(forward,w,q,mu,lambda,delta,low,ti,tj,normal,left,right,face);
        const R s=limitViscousTransfer(reverse,wr,qr,mu,lambda,delta,low,tj,ti,
            scale(normal,R(-1)),right,left,face);
        CHECK(t>=0 && t<=1 && t==s);
        CHECK(w==-wr && q==-qr && aligned(forward,scale(reverse,R(-1))));
        if(t==0) {
            ++untouched;
            CHECK(w==power && q==sn && aligned(forward,stress));
        } else ++changed;
        const L mass=std::max(4*L(mu)/3,L(lambda)/cv)*delta;
        const L energy=w+L(lambda)*q;
        const L kinetic=product(forward,forward)/(2*mass);
        const L tolerance=128*eps*(1+mass*u*u+std::abs(L(power))+std::abs(L(sn)*lambda)
            +L(lambda)*delta*(ti+tj)+kinetic);
        CHECK(mass*cv*(ti-low)+energy-product(left,forward)-kinetic>=-tolerance);
        CHECK(mass*cv*(tj-low)-energy+product(right,forward)-kinetic>=-tolerance);
    }
    CHECK(changed>10000 && untouched>1000);
    const V n{1,0,0},shift{-4,8,16};
    for(const R grad:{R(-200),R(0),R(200)}) {
        V a{2,8,0},b=a;
        const V l{1,2,-3},r{-3,4,1},f{-1,3,-1};
        R w=dot(f,a),wb=dot(add(f,shift),b),q=grad,qb=grad;
        const auto t=limitViscousTransfer(a,w,q,R(1),R(1),R(2),R(1),R(50),R(50),n,l,r,f);
        const auto u=limitViscousTransfer(b,wb,qb,R(1),R(1),R(2),R(1),R(50),R(50),n,
            add(l,shift),add(r,shift),add(f,shift));
        CHECK(t==u && aligned(a,b) && q==qb && ((t==0)==(grad==0)));
        CHECK(std::abs(L(wb)-w-product(shift,a))<512*eps);
    }
}

static void stageInterpolation() {
    // Tiny finite-volume fluxes and mesh increments can be lost separately.
    for(R direction:{R(-1),R(1)}){
        const R step=R(eps)/R(32);
        ugkp::gpu::CompensatedValue<R> q{R(1),R(0)};
        L volume=1;
        for(int n=0;n<4096;++n){
            const L next=volume+L(direction)*step;
            q=ugkwp::transport::windowIncrement(q.high,q.low,R((volume-next)/next),R(L(step)/next),R(2));
            volume=next;
        }
        CHECK(std::abs((L(q.high)+q.low)*volume-(L(1)+L(8192)*step))<=eps);
    }
    using ugkwp::transport::stageBlend;
    std::mt19937 gen(91267);
    std::uniform_real_distribution<R> mantissa(R(.5),R(1));
    for(R weight:{R(.25),R(.5),R(2)/R(3)}) {
        for(int i=0;i<20000;++i) {
            const R sign=i%2?R(-1):R(1);
            const R a=std::ldexp(sign*mantissa(gen),int(gen()%201)-100);
            const R b=std::ldexp(mantissa(gen),int(gen()%201)-100);
            CHECK(stageBlend(a,a,weight)==a);
            const R value=stageBlend(a,b,weight);
            const L expected=(1-L(weight))*a+L(weight)*b;
            CHECK(std::isfinite(value) && value>=std::min(a,b) && value<=std::max(a,b));
            CHECK(std::abs(L(value)-expected)<=2*eps*(std::abs(L(a))+b));
        }
        const R tiny=std::numeric_limits<R>::denorm_min();
        CHECK(stageBlend(tiny,tiny,weight)==tiny);
        const R high=std::numeric_limits<R>::max();
        for(R a:{high,-high}) {
            const R value=stageBlend(a,-a,weight);
            CHECK(std::isfinite(value) && std::abs(L(value)-(1-2*L(weight))*a)<=2*eps*high);
            CHECK(stageBlend(a,a,weight)==a);
        }
    }
}

static void sstStage() {
    using namespace ugkwp::transport;
    std::mt19937 gen(68192);
    std::uniform_real_distribution<R> unit(0,1);
    int explicitStages=0,splitStages=0,limited=0;
    for(int i=0;i<60000;++i) {
        const R dt=std::exp(R(-18)+R(11)*unit(gen));
        const R floor=std::exp(R(-34)+R(30)*unit(gen));
        const R stock=floor+std::exp(R(-25)+R(37)*unit(gen));
        const R p=stock*unit(gen)/dt;
        const R d=std::exp(R(-7)+R(14)*unit(gen))/dt;
        const R nextFloor=floor*(R(.05)+R(3)*unit(gen));
        const R ratio=R(.1)+R(2)*unit(gen);
        const R volume=std::exp(R(-30)+R(31)*unit(gen));
        const R out=(stock+dt*p)*(R(.05)+R(2)*unit(gen))*(volume/dt);
        R source=p,decay=d;
        explicitStageSource(stock,floor,dt,source,decay);
        const L linear=L(p)-L(d)*stock;
        const L error=8*eps*(L(stock)+floor+dt*(p+L(d)*stock));
        const L margin=L(stock)-floor+dt*linear;
        if(decay==0) {
            ++explicitStages;
            CHECK(margin>=-error);
            CHECK(std::abs(linear-source)*dt<=error);
        } else {
            ++splitStages;
            CHECK(margin<=error && source==p && decay==d);
        }
        const R frac=implicitDonor(stock,source,decay,floor,nextFloor,dt,volume,out);
        const L available=L(stock)-floor+dt*((decay==0?linear:p)-L(decay)*nextFloor);
        const L sent=L(frac)*out*dt/volume;
        const L slack=error+16*eps*(std::abs(available)+sent+L(dt)*decay*nextFloor);
        CHECK(frac>=0 && frac<=1 && sent<=std::max(available,L(0))+slack);
        if(frac<1)++limited;
        const R value=advanceExcess(stock,source,decay,floor,nextFloor*ratio,dt,ratio,dt*ratio/volume,-frac*out);
        const L exact=(L(stock)-floor+nextFloor+dt*(decay==0?linear:p)-sent)*ratio/(1+L(dt)*decay);
        const L budget=8*slack*ratio/(1+L(dt)*decay)+16*eps*nextFloor*ratio;
        CHECK(std::abs(value-exact)<=budget);
        CHECK(value>=-budget);
        if(available>=0)CHECK(L(value)+budget>=L(nextFloor)*ratio);
    }
    CHECK(explicitStages>20000 && splitStages>20000 && limited>15000);
    for(R dt:{R(.25),R(.1),R(.01),R(.001)}) {
        auto advance=[&](R x) {
            R p=R(.5),d=R(2);
            explicitStageSource(x,R(.001),dt,p,d);
            CHECK(d==0);
            return advanceExcess(x,p,d,R(.001),R(.001),dt,R(1),dt,R(0));
        };
        const R x=R(1),b=advance(advance(x));
        const R rk2=stageBlend(x,b,R(.5));
        const R rk3=stageBlend(x,advance(stageBlend(x,b,R(.25))),R(2)/R(3));
        const L a=-2*L(dt),s=1+a+a*a/2;
        CHECK(std::abs(rk2-(.25L+.75L*s))<=8*eps);
        CHECK(std::abs(rk3-(.25L+.75L*(s+a*a*a/6)))<=8*eps);
    }
}

static void transport() {
    stageInterpolation();
    sstStage();
    viscousTransfer();
    using namespace ugkwp::transport;
    std::mt19937 gen(20261224);
    std::uniform_real_distribution<double> a(0,1);
    for(int it=0;it<60000;++it) {
        const R h=std::exp(R(a(gen)*15-20)), v=std::exp(R(a(gen)*20-22));
        const R rho=R(a(gen)*10+.01), floor=rho*R(1e-10);
        const R stock=floor+std::exp(R(a(gen)*26-14)), q=R(a(gen)*1.e6);
        const R decay=R(a(gen)*200/h);
        const R out=R((stock+q*h)*v/h*(.1+10*a(gen)));
        const R massRatio=R(.1)+R(2)*R(a(gen)), vRatio=R(.1)+R(2)*R(a(gen));
        const R newBase=floor*massRatio;
        const R frac=implicitDonor(stock,q,decay,floor,newBase,h,v,out);
        CHECK(std::isfinite(frac) && frac>=0 && frac<=1);
        const L available=L(stock)-floor+L(h)*(q-L(decay)*newBase);
        const L sent=L(h)*frac*out/v;
        CHECK(sent<=std::max(available,L(0))+8*eps*(stock+L(q)*h));
        if(available>2*L(h)*out/v) CHECK(frac==1);
        const R scale[]={frac,R(a(gen))};
        const R flux=it%2?out:-out;
        const R owner=directedFlux(flux,0,1,scale);
        CHECK(owner==-directedFlux(-flux,1,0,scale));
        CHECK(directedFlux(-out,0,-1,scale)==-out);
        CHECK(directedFlux(out,0,-1,scale)==out*frac);

        const R baseAfter=newBase*vRatio;
        const R value=advanceExcess(stock,q,decay,floor,baseAfter,h,vRatio,h*vRatio/v,-frac*out);
        const L exact=(L(stock)+L(h)*q+L(newBase)-floor-sent)*vRatio/(1+L(h)*decay);
        const L mag=((L(stock)+L(h)*q+sent+newBase+floor)*vRatio)/(1+L(h)*decay)+baseAfter;
        CHECK(std::abs(L(value)-exact)<32*eps*mag);
        if(available>=0)CHECK(L(value)+32*eps*mag>=baseAfter);
        const R mass=R(2)*R(a(gen))-R(1);
        const R mobile=excessFlux(mass*floor,mass,floor);
        CHECK(mobile==0);
        CHECK(advanceExcess(floor,R(0),R(0),floor,baseAfter,h,vRatio,h*vRatio/v,mobile)==baseAfter);
        const R w=R(a(gen)), ml=R(a(gen)), mr=R(a(gen));
        const auto e=interpolateEddy(w,ml,mr,R(1000),R(1200),R(.9));
        const R g=conductance(R(.01),R(.03),e,R(700),R(1),R(1.5),R(5));
        const L mu=L(w)*ml+(1-L(w))*mr;
        const L k=(L(w)*ml*1000+(1-L(w))*mr*1200)/.9L;
        const L diag=std::max(4*(mu+.01L)/3,(k+.03L)/700)*7.5L;
        CHECK(relative(g,diag)<9*eps);
        const R D[]={ml,mr,R(.25)};
        const R mob=speciesMobilityBound(D,rho,w,R(.75));
        const L limit=std::max({L(ml),L(mr),.25L});
        CHECK(relative(mob,L(rho)*(limit+L(w)/.75L))<6*eps);
        const R binary[]={ml,mr};
        const L binaryExact=L(rho)*(L(w)*mr+(1-L(w))*ml+L(w)/.75L);
        CHECK(binaryExact<=L(speciesMobilityBound(binary,rho,w,R(.75)))*(1+6*eps));
        CHECK(relative(combinedCourant(R(.45),R(.45),h,g,rho*v),
            .45L+.45L*h*diag/(L(rho)*v))<13*eps);
    }
    const auto base=ugkwp::defaultSstCoefficientsT<R>();
    CHECK(base.c1==R(10) && base.b1==R(1));
    ugkwp::SstModelInput<double> supplied;
    supplied.b1=2;
    supplied.productionLimit=3;
    auto configured=base;
    ugkwp::configureSstModel(configured,supplied);
    CHECK(configured.b1==R(2) && configured.c1==R(3));
    CHECK(2*ugkwp::sstNut<R>(R(1),R(1),R(64),R(1),configured)
        ==ugkwp::sstNut<R>(R(1),R(1),R(64),R(1),base));
    CHECK(ugkwp::waleNut(R(.5),R(.01),R(0),R(0),R(1.e-25))==0);
    for(int i=-6;i<=8;++i) {
        const R scale=std::pow(R(10),R(i));
        const R a2=scale*scale, b2=R(1.2)*a2*a2;
        const long double num=std::pow(L(b2),1.5L);
        const long double den=std::pow(L(a2),2.5L)+std::pow(L(b2),1.25L);
        const R nut=ugkwp::waleNut(R(.5),R(.01),a2,b2,R(1.e-25));
        CHECK(relative(nut,den>1.e-25L?2.5e-5L*num/den:0.L)<32*eps);
    }
    using ugkptransport::Vector3;
    const auto traction=ugkptransport::openFoamNewtonianTraction(R(2),
        Vector3{0,1,0},Vector3{-3,0,0},Vector3{0,-3,0},Vector3{3,0,0},Vector3{0,0,0});
    CHECK(traction.x==0 && traction.y==0 && traction.z==0);

    for (R c1 : {R(1),R(2),R(3),R(5),R(10),R(17)}) {
        auto c=base; c.c1=c1;
        const R prod=ugkwp::sstKProduction(R(2),R(3),R(1),R(1.e6),c);
        CHECK(relative(prod,L(c1)*base.betaStar*6)<4*eps);
        CHECK(ugkwp::sstKProduction(R(2),R(3),R(1),R(.01),c)==R(.01));
        for(R div : {R(-13),R(0),R(41)}) for(R cross : {R(-123),R(100)}) {
            const auto t=ugkwp::sstSplitSources(R(1.4),R(2),R(3),div,prod,R(12),R(4),
                R(.4),R(.6),cross,c);
            const auto w=ugkwp::sstOmegaSource(R(1.4),R(2),R(3),div,R(12),R(4),R(.4),R(.6),cross,c);
            CHECK(t.kDecay>=0 && t.omegaDecay>=0 && t.kProduction>=0 && t.omegaProduction>=0);
            CHECK(std::abs(t.omegaProduction-R(1.4)*3*t.omegaDecay-w)
                <16*eps*(1+std::abs(w)+t.omegaProduction));
        }
    }
}

static void wall() {
    using namespace Foam::gpuThermal;
    using namespace ugkp::contact;
    const ugkwp::ParticleCaloric law{};
    L balance=0,maxJump=0;
    int cases=0;
    for(R d : {R(.5e-6),R(1e-6),R(3e-6),R(130e-6)})
    for (R t : {R(300),R(410),R(900),R(2320),R(2327),R(3100),R(5000)})
    for (R tw : {R(400),R(1300),R(2327),R(3500)})
    for (R shift : {R(-25),R(0),R(20)})
    for (R dt : {R(1.8e-7),R(2e-6),R(.00025)})
    for (R fraction : {R(1),R(.25),R(.125),R(.0625)})
    for (int n : {1,12,1000,100000}) {
        const R mass=R(2800)*wallInterfacePi*d*d*d/R(6);
        const R parcel=R(5e-8);
        const R area=R(.0002076),delta=R(2000)/fraction,v=area*R(.001)*fraction;
        const LensMaterial mat{8,1278000};
        const R limit=lensConductanceLimit(area,delta,v,mat,dt,1,1);
        const R g=lensConductance(R(.5)*d,R(0),R(1.45e-8),R(.22),R(ugkp::spreadLensRatio));
        const R integral=std::min(g,limit*mass/(n*parcel))*dt;
        auto s=ugkwp::ParticleThermalCarry<R>{t,0};
        const R wallT=interfaceTemperature(tw,310,310+shift);
        const auto publication=ugkwp::publishGapThermalHeat(s,wallT,mass,parcel,integral,R(300),R(5000),law);
        const L wall=publication.wallEnergy;
        CHECK(publication.valid && std::isfinite(wall) && wall*(t-wallT)>=0);
        const L particle=(L(law.enthalpy(s.temperature))-law.enthalpy(t)+s.specificEnthalpyResidual)*parcel;
        balance=std::max(balance,relative(particle,-wall));
        CHECK(std::abs(particle+wall)<8*eps*(std::abs(wall)+L(parcel)*1e-6L));
        const L jump=std::abs(wall)*n*(1/(L(area)*8*delta*dt)+1/(L(v)*1278000));
        maxJump=std::max(maxJump,jump/std::max(1e-9L,std::abs(L(t)-wallT)));
        CHECK(maxJump<.50002L);
        ++cases;
    }
    auto s=ugkwp::ParticleThermalCarry<R>{600,0};
    auto bad=ugkwp::publishGapThermalHeat(s,R(-1),R(1),R(1),R(1),R(300),R(5000),law);
    CHECK(!bad.valid && s.temperature==600 && s.specificEnthalpyResidual==0);
    bad=ugkwp::publishParticleWallEnergy(s,R(1e6),R(GPU_REAL_MAX),R(300),R(5000),law);
    CHECK(!bad.valid && s.temperature==600 && s.specificEnthalpyResidual==0);
    const auto clipped=ugkwp::publishParticleWallEnergy(s,R(1e9),R(.5),R(300),R(700),law);
    CHECK(clipped.valid && s.temperature==700);
    CHECK(relative(clipped.wallEnergy,-.5L*(law.enthalpy(700)-law.enthalpy(600)))<4*eps);
    std::cout<<" heat_cases="<<cases<<" ledger_rel="<<balance<<" max_jump="<<maxJump;
}

static void wallResistance() {
    using namespace Foam::gpuThermal;
    L worst=0;
    for (double a:{0.,1.e-10,.003,4.,1.e5})
    for (double duration:{1.e-9,2.e-5,.02,10.})
    for (R series:{R(0),R(1.e-10),R(2.e-5),R(.03)}) {
        const double b=a+duration;
        const R eff=R(1540);
        const R got=contactConductanceIntegral(1,1,a,b,series,0,eff,true);
        const L c=std::sqrt(std::acos(-1.L))/eff, u0=std::sqrt(L(a));
        const L du=L(b-a)/(std::sqrt(L(b))+u0);
        L exact=0;
        if (series==0) exact=2*du/c;
        else if (c*du/(series+c*u0)>1e-3L)
            exact=2*(du-series/c*std::log1p(c*du/(series+c*u0)))/c;
        else {
            const L nodes[]={.3399810435848562648026658L,.8611363115940525752239465L};
            const L weights[]={.6521451548625461426269361L,.3478548451374538573730639L};
            for(int i=0;i<2;++i) for (int sign:{-1,1}) {
                const L u=u0+du*(1+sign*nodes[i])/2;
                exact+=weights[i]*u/(series+c*u);
            }
            exact*=du;
        }
        worst=std::max(worst,relative(got,exact));
        CHECK(std::isfinite(got) && got>0 && relative(got,exact)<64*eps);
        const R half=R(1.e-4);
        const auto owner=contactConductanceIntegral(1,1,a,b,series,0,eff,true,half);
        const auto parts=contactConductanceIntegral(1,1,a,(a+b)/2,series,0,eff,true,half)
            +contactConductanceIntegral(1,1,(a+b)/2,b,series,0,eff,true,half);
        CHECK(std::isfinite(owner) && owner>0);
        CHECK(relative(owner,parts)<(sizeof(R)==4?2e-5L:5e-12L));
    }
    CHECK(contactConductanceIntegral(1,1,0,0,0,0,1,true)==0);
    CHECK(contactConductanceIntegral(1,1,0,1,2,0,1,false)==R(.5));
    std::cout<<" resistance_rel="<<worst;
}
template<class F> static void rejects(const F& f) {
    bool bad=false;
    try{f();}catch(const std::runtime_error&){bad=true;}
    CHECK(bad);
}
static void boundaries() {
    using namespace ugkp::boundary;
    using V=std::array<L,3>;
    const auto dot=[](const V& a,const V& b) {
        return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    };
    const auto normal=[&](V a) {
        const L mag=std::sqrt(dot(a,a));for(auto& x:a)x/=mag;return a;
    };
    const auto cross=[](const V& a,const V& b) {
        return V{{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};
    };
    std::mt19937 gen(76243);
    std::uniform_real_distribution<double> d(-1,1);
    L worst=0;
    Definition def;
    def.faces.resize(7);
    for(int f=1;f<5;++f)def.faces[f].geometry=1;
    def.noSwirl=true;
    def.wedges.resize(2);
    for(int it=0;it<100000;++it) {
        V a=normal({d(gen),d(gen),d(gen)}), n=normal(cross(a,{d(gen),d(gen),d(gen)}));
        V radial=cross(n,a), u={d(gen),d(gen),d(gen)};
        const L angle=.01L+.13L*std::abs(d(gen)),c=std::cos(angle),s=std::sin(angle);
        for(int side=0;side<2;++side) {
            auto& w=def.wedges[side];w.begin=1+2*side;w.count=2;
            const int sign=side?-1:1;
            for(int i=0;i<3;++i) {
                w.axis[i]=R(sign*a[i]);w.centreNormal[i]=R(sign*n[i]);
                for(int j=0;j<3;++j)
                    w.faceTransform[3*i+j]=R(a[i]*a[j]+c*(n[i]*n[j]+radial[i]*radial[j])
                        +sign*s*(n[i]*radial[j]-radial[i]*n[j]));
            }
            std::array<R,3> q{{R(u[0]),R(u[1]),R(u[2])}}, m=q, swirl{{R(n[0]),R(n[1]),R(n[2])}};
            w.rotate(q[0],q[1],q[2]);w.mirrorMean(m[0],m[1],m[2]);
            w.rotate(swirl[0],swirl[1],swirl[2]);
            L projected=0,shear=0,energy=0;
            for(int i=0;i<3;++i) {
                const L reference=c*u[i]+(1-c)*dot(a,u)*a[i]+sign*s*cross(a,u)[i];
                worst=std::max(worst,std::abs(reference-q[i]));
                const L mirror=u[i]-2*n[i]*dot(n,u);
                CHECK(std::abs(m[i]-(u[i]+mirror)/2)<5*eps);
                projected+=m[i]*n[i];
                shear+=swirl[i]*radial[i];
                energy+=L(q[i])*q[i];
            }
            CHECK(std::abs(projected)<5*eps);
            CHECK(std::abs(energy-dot(u,u))<16*eps);
            CHECK(std::abs(shear+sign*s)<4*eps);
        }
        validate(def);
    }
    CHECK(worst<6*eps);
    std::cout<<" rotation_abs="<<worst;
    const std::array<int,7> owners{{0,0,1,0,1,0,1}};
    validateSingleLayer(def.wedges,2,owners);
    rejects([&]{validateSingleLayer(def.wedges,3,owners);});
    auto duplicate=owners;duplicate[1]=1;
    rejects([&]{validateSingleLayer(def.wedges,2,duplicate);});
    const auto view=[&](const Definition& a) {
        return View{a.faces.data(),a.functions.data(),a.terms.data(),int(a.faces.size()),
            a.wedges.data(),int(a.wedges.size()),a.noSwirl};
    };
    CHECK(needsCheckpoint(def));
    CHECK(!wedgeForFace(view(def),0)&&!wedgeForFace(view(def),5));
    CHECK(wedgeForFace(view(def),2)==def.wedges.data());
    CHECK(wedgeForFace(view(def),3)==def.wedges.data()+1);
    def.functions={{FunctionKind::Table,Bounds::Repeat,0,2,0},
                   {FunctionKind::Polynomial,Bounds::Clamp,2,2,0}};
    def.terms={Term::table(100000000,1),Term::table(100000000.25,4),
               Term::polynomial(3,2),Term::polynomial(-2,1)};
    std::vector<int> iv;std::vector<double> rv;
    encode(def,iv,rv);
    auto r=decode(iv,rv);
    CHECK(r.noSwirl&&r.wedges.size()==2);
    CHECK(evaluate(view(r),0,100000001.125,0)==R(2.5));
    CHECK(evaluate(view(r),1,3,0)==R(21));
    std::vector<int> i2;std::vector<double> r2;encode(r,i2,r2);CHECK(iv==i2&&rv==r2);
    i2.pop_back();rejects([&]{decode(i2,rv);});
    r2.pop_back();rejects([&]{decode(iv,r2);});
    i2=iv;i2.back()=std::numeric_limits<int>::max();rejects([&]{decode(i2,rv);});
    r2=rv;r2.back()=std::numeric_limits<double>::quiet_NaN();rejects([&]{decode(iv,r2);});
    r.wedges[1].begin=2;rejects([&]{validate(r);});
    r=def;r.wedges[1].faceTransform[2]+=R(.1);rejects([&]{validate(r);});
    WedgePatch averaged;
    averaged.count=8192;averaged.axis[0]=1;averaged.centreNormal[2]=1;
    averaged.faceTransform[0]=1;
    const R scale=R(1.+256*std::numeric_limits<double>::epsilon());
    averaged.faceTransform[4]=averaged.faceTransform[8]=scale*R(std::cos(.03));
    averaged.faceTransform[5]=-(averaged.faceTransform[7]=scale*R(std::sin(.03)));
    validateWedge(averaged);
    if(sizeof(R)==8) {
        auto shortPatch=averaged;shortPatch.count=2;
        rejects([&]{validateWedge(shortPatch);});
    }
    averaged.faceTransform[4]+=R(1e-4);
    rejects([&]{validateWedge(averaged);});
    r=def;r.wedges.pop_back();rejects([&]{validate(r);});
    r=def;r.wedges.clear();rejects([&]{validate(r);});
    r.noSwirl=false;encode(r,iv,rv);
    CHECK(iv.size()==3+r.faces.size()*FaceInts+r.functions.size()*FunctionInts);
    CHECK(!decode(iv,rv).noSwirl);
    iv.assign(3+LegacyFaceInts,0);iv[0]=1;
    for(int i=0;i<LegacyComponents;++i)iv[9+i]=-1;
    rv.assign(LegacyFaceReals,0);
    const auto old=decode(iv,rv);
    CHECK(old.faces.size()==1&&old.faces.front().solidMode==-1&&!needsCheckpoint(old));
}

static void diagnosticBuckets() {
    using namespace ugkp::diagnostics;
    DeviceContext context{};
    for(int site:{2623,2624})for(int component:{0,1})for(int sign:{-1,0,1}) {
        const auto r=makeRecord(Code::AccuracyResidual,site,27,0,EntityKind::Cell,19,
            component,sign*1.e-12,2.e-12,2.e-12);
        recordWarning(&context,r);
        CHECK(formatRecord(r,nullptr).find(sign<0?"correction=negative":"correction=nonnegativeFloor")!=std::string::npos);
    }
    const auto snapshot=takeSnapshot(context);
    CHECK(!snapshot.hasFatal&&snapshot.warnings.size()==8);
    for(const auto& w:snapshot.warnings)CHECK(w.count==(w.sample.observed<0?1u:2u)&&!w.overflow);
    WarningSlot slot{};slot.count=0xffffffffu-32u;
    detail::saturatingIncrement(slot,32u);
    CHECK(slot.count==0xffffffffu&&!slot.overflow);
    detail::saturatingIncrement(slot,2u);
    CHECK(slot.count==0xffffffffu&&slot.overflow);
}

static void shearDiffusion()
{
    using namespace ugkwp::transport;
    using Scheme=DefectScheme<R>;
    for(R dl:{R(.2),R(1),R(2),R(4),R(5),R(10),R(16),R(31),R(46),R(48),R(64),R(100),R(128)})
    for(R ratio:{R(.001),R(.01),R(.0625),R(.3),R(.5),R(1)})
    for(R external:{R(.1),R(.5),R(1)}) {
        const R dr=dl*ratio;
        const int branch=Scheme::branch(dl);
        const R g=Scheme::faceWeight(R(1),Scheme::activeFraction(dl,external),
            Scheme::activeFraction(dr,external));
        const R ul=R(96),ur=R(-32),el=R(17)+R(.5)*ul*ul,er=R(5)+R(.5)*ur*ur;
        SpecificIncrement<R> face{{ul-ur,0,0,el-er,0,0}},inward{};
        for(int k=0;k<6;++k)inward.q[k]=-face.q[k];
        const auto l=specificRhs<R>(inward,0,ul,0,0,el,0,0,dl);
        const auto r=specificRhs<R>(face,0,ur,0,0,er,0,0,dr);
        SpecificIncrement<R> a{},b{};
        for(int j=0;j<Scheme::stages(branch);++j){
            const R weight=Scheme::coefficient(j,branch);
            const auto flux=defectFaceFlux(a,b,g);
            for(int k=0;k<6;++k){
                a.q[k]=Scheme::sweep(a.q[k],l.q[k],dl*flux.q[k],weight);
                b.q[k]=Scheme::sweep(b.q[k],r.q[k],-dr*flux.q[k],weight);
            }
        }
        const auto flux=defectFaceFlux(a,b,g);
        const L impulse=face.q[0]+flux.q[0],energy=face.q[3]+flux.q[3];
        const L leftU=ul-dl*impulse,rightU=ur+dr*impulse;
        const L leftE=el-dl*energy,rightE=er+dr*energy;
        CHECK(leftU>=ur && leftU<=ul && rightU>=ur && rightU<=ul);
        CHECK(leftE>=L(.5)*leftU*leftU+5 && rightE>=L(.5)*rightU*rightU+5);
        const L tolerance=128*eps*(1+L(dl))*el;
        CHECK(std::abs(energy*(ul-ur)-impulse*(el-er))*(dl/(ul-ur))<=tolerance);
    }
    const auto base=specificRhs<R>({{8,3,-6,90,8,10}},2,1,2,-2,16,1,3,R(.25));
    const auto shifted=specificRhs<R>({{14,1,-2,113,8,10}},2,4,1,0,20,1,3,R(.25));
    for(int k:{0,1,2,4,5})CHECK(base.q[k]==shifted.q[k]);
    CHECK(shifted.q[3]==base.q[3]+3*base.q[0]-base.q[1]+2*base.q[2]);
}

static void parabolic() {
    shearDiffusion();
    using namespace ugkwp::transport;
    using Scheme=DefectScheme<R>;
    L worst=0;
    for(int which=0;which<Scheme::branches;++which) {
        const R bound=Scheme::bound(which);
        const int stages=Scheme::stages(which);
        CHECK(Scheme::branch(bound)==which);
        std::vector<R> coefficients;
        for(int j=0;j<stages;++j)coefficients.push_back(Scheme::coefficient(j,which));
        for(int i=0;i<=65536;++i) {
            const R lambda=bound*R(i)/R(32768);
            R x=0;
            for(R coefficient:coefficients)x=Scheme::sweep(x,R(1),lambda*x,coefficient);
            const L residual=1-(1+L(lambda))*x;
            worst=std::max(worst,std::abs(residual));
            CHECK(4*L(bound)*std::abs(residual)<=1);
            CHECK(residual<=2*eps*L(bound));
            const L p=1-L(lambda)*x;
            CHECK(p>0 && (L(lambda)+2)*p<=2+8*eps);
        }
    }
    std::cout<<" defect_residual="<<worst;
    std::mt19937 rng(8572);std::uniform_real_distribution<double> d(0,1);
    for(int it=0;it<20000;++it) {
        R a=R(d(rng)),g=R(d(rng)),h=R(d(rng)),target=R(.05+.94*d(rng));
        const R dt=target/Scheme::courant(a,target,h,g);
        const R species=R(4)*R(d(rng));
        const R safe=target/Scheme::courant(a,target,h,g,species);
        CHECK(safe<=dt);
        CHECK(safe*(a/target+h+species)<=1+8*eps);
        CHECK(dt*a<=target*(1+5*eps));
        CHECK(dt*g<=Scheme::bound()*(1+5*eps));
        const auto t=Scheme::activeFraction(dt*g,dt*(a+h));
        CHECK(t>=0 && t<=1 && dt*(a+h+(1-t)*g)<=1+12*eps);
        const R t2=R(d(rng));
        const R f=Scheme::faceWeight(g,t,t2);
        CHECK(f==Scheme::faceWeight(g,t2,t));
        CHECK(dt*(a+h+g-f)<=1+12*eps);
        SpecificIncrement<R> q1{},q2{};
        for(int k=0;k<6;++k){q1.q[k]=R(d(rng));q2.q[k]=R(d(rng));}
        auto x=defectFaceFlux(q1,q2,f),y=defectFaceFlux(q2,q1,f);
        for(int k=0;k<6;++k)CHECK(x.q[k]==-y.q[k]);
        auto rhs=specificRhs<R>({{4,8,-16,64,32,128}},4,1,2,-4,16,8,32,dt);
        for(int k=0;k<6;++k)CHECK(rhs.q[k]==0);
    }
    CHECK(Scheme::activeFraction(R(0),R(2))==0);
    CHECK(Scheme::activeFraction(R(.75),R(.25))==0);
}

struct LinearPoreGas {
    R enthalpy(int k,R t) const {return R(1100+30*k)*t+R(12345*k);}
};

template<std::size_t N> static void pores() {
    using namespace chmt::dry;
    static_assert(std::is_same<R,PhysicalReal>::value,"incorrect material precision");
    for(int i=0;i<1024;++i){
        PoreFaceState<N> a{},b{};
        a.density=R(.25);b.density=R(2.25);
        a.temperature=R(444);b.temperature=R(2200);
        const R dx=R(.00025),u=R(i%9-4),kappa=R(.01);
        std::array<R,N> d{};
        R sumA=0,sumB=0;
        for(std::size_t k=0;k<N;++k){
            sumA+=(a.massFraction[k]=R(1+((i+5)*(k+1))%79));
            sumB+=(b.massFraction[k]=R(1+((i+1)*(k+3))%121));
            d[k]=R(1+k)*R(1e-5);
        }
        for(std::size_t k=0;k<N;++k){
            a.massFraction[k]/=sumA;b.massFraction[k]/=sumB;
        }
        const auto left=poreFaceFlux(a,b,dx,u,d,kappa,LinearPoreGas{});
        const auto right=poreFaceFlux(b,a,dx,-u,d,kappa,LinearPoreGas{});
        L total=0,diff=0,energy=-(L)kappa*(b.temperature-a.temperature)/dx;
        const auto& donor=u>=0?a:b;
        for(std::size_t k=0;k<N;++k){
            total+=left.species[k];diff+=left.diffusion[k];
            energy+=L(left.advection[k])*LinearPoreGas{}.enthalpy(k,donor.temperature)
                +L(left.diffusion[k])*LinearPoreGas{}.enthalpy(k,(a.temperature+b.temperature)/2);
            CHECK(left.species[k]==-right.species[k]&&left.speciesEnergy[k]==-right.speciesEnergy[k]);
        }
        CHECK(std::abs(diff)<=4*N*eps);
        CHECK(std::abs(total-L(u)*donor.density)<=16*N*eps);
        CHECK(std::abs(energy-left.energy)<=32*N*eps*(std::abs(energy)+1.e5));
        CHECK(left.energy==-right.energy);
        CHECK((N==1)==(left.suctionDiffusionConductance==0));
        CHECK(left.diffusionLossLeft==right.diffusionLossRight);
        CHECK(left.diffusionLossRight==right.diffusionLossLeft);
        if constexpr(N==1){
            CHECK(left.diffusion[0]==0);
            CHECK(left.diffusionLossLeft==0&&left.diffusionLossRight==0);
            CHECK(left.species[0]==u*donor.density);
            auto noDiffusion=poreFaceFlux(a,b,dx,u,std::array<R,1>{},kappa,LinearPoreGas{});
            CHECK(noDiffusion.energy==left.energy);
        }else{
            CHECK(left.diffusionLossLeft>0&&left.diffusionLossRight>0);
            for(std::size_t k=0;k<N;++k){
                const L allowance=16*N*eps*std::max(left.diffusionLossLeft,left.diffusionLossRight);
                CHECK(left.diffusion[k]<=left.diffusionLossLeft*a.massFraction[k]+allowance);
                CHECK(-left.diffusion[k]<=left.diffusionLossRight*b.massFraction[k]+allowance);
            }
        }
        MaterialState<2,N> one{},two{};
        exchangePoreFlux(one,two,left,R(.006),R(1.e-5));
        CHECK(one.energy==-two.energy);
        for(std::size_t k=0;k<N;++k)CHECK(one.poreMass[k]==-two.poreMass[k]);
    }
}

static void packing() {
    using chmt::implicitMaterial::transportedPorosity;
    for(double v : {1.,1e-5,1e-10,1e-18}){
        for(double scale:{.999,-.01,0.,.01}){
            for(double drift:{-1.e-13,1.e-13}){
                const double delta=v*(scale+drift),next=v*(1+scale);
                CHECK(transportedPorosity(0,v,delta,v,next,true,1e-10)==0);
                CHECK(transportedPorosity(0,v,delta,v,next,false,1e-10)!=0);
                CHECK(transportedPorosity(0,v,delta,v,next,true,0)!=0);
            }
        }
        for(double sign:{-1.,1.}){
            const double sweep=sign*v*.075,transfer=sweep*.84;
            chmt::implicitMaterial::DenseSweep dense,partial;
            dense.add(transfer,transfer,sweep);
            partial.add(.8*transfer,transfer,sweep);
            CHECK(transportedPorosity(0,v*.97,transfer,v,v+sweep,true,1e-10,dense)==0);
            CHECK(transportedPorosity(0,v*.97,transfer,v,v+sweep,false,1e-10,dense)!=0);
            CHECK(transportedPorosity(0,v*.97,transfer,v,v+sweep*1.01,true,1e-10,dense)!=0);
            CHECK(transportedPorosity(0,v*.97,.8*transfer,v,v+sweep,true,1e-10,partial)!=0);
            CHECK(transportedPorosity(0,v*.97,transfer-.01*v*.97,v,v+sweep-.01*v,true,1e-10,dense)==0);
        }
        CHECK(transportedPorosity(0,v,v*.001,v,v,true,1.e-10)<0);
        CHECK(transportedPorosity(0,v,-v*.001,v,v,true,1.)>0);
        CHECK(std::abs(transportedPorosity(.2,v,-v*.125,v,v,false,1e-10)-.3)<1e-14);
    }
}

template<int N> static void surfaceComposition(){
    for(R slope:{R(.5),R(1),R(2),R(4),R(9)}){
        chmt::DrySurfaceCompositionStep<R,N> step;
        R target[N],x[N],trace[N];
        for(int s=0;s<N;++s)x[s]=target[s]=s?R(.125):1-R(.125)*(N-1);
        if constexpr(N>1){x[1]+=R(.001);x[0]-=R(.001);}
        R change=1;
        for(int it=0;it<16&&change>R(8)*eps;++it){
            for(int s=0;s<N;++s){
                trace[s]=target[s]-slope*(x[s]-target[s]);
                CHECK(trace[s]>=0&&trace[s]<=1);
            }
            change=step.advance(x,trace,R(.5),false);
            R sum=0;
            for(int s=0;s<N;++s){CHECK(x[s]>=0&&x[s]<=1);sum+=x[s];}
            CHECK(std::abs(sum-1)<=N*eps);
        }
        CHECK(change<=R(8)*eps);
        for(int s=0;s<N;++s)CHECK(std::abs(x[s]-target[s])<=R(8)*eps);
        const R old=x[0];
        CHECK(step.advance(x,trace,R(.5),true)==0&&x[0]==old);
    }
}

void injectionInventory()
{
    using namespace ugkp::exchange;
    CHECK(injectedParticleId(0,0)==firstInjectedIdentity);
    CHECK(injectedParticleId(injectionSourceLimit-1,injectionSerialLimit-1)==~0ULL);
    struct Parcel {unsigned long long id;};
    const std::vector<Parcel> packets{{0},{injectedParticleId(2,18)},{injectedParticleId(1,5)},
        {injectedParticleId(2,7)}};
    for(bool dispersion:{false,true}){
        ParticleSamplingHistory history;
        history.initialize(packets,3,dispersion);
        CHECK(history.matches(dispersion?packets.size():0,3));
        CHECK((history.serials==std::vector<unsigned long long>{0,6,19}));
    }
    for(R mass:{R(4e-15),R(2e-7),R(.21),R(1)}){
        for(int n:{1,2,9,31,1499,59125,1000000,16777217,16777221,2147483619}){
            const R exact=R(n)*mass;
            for(R available:{std::nextafter(exact,R(0)),exact,std::nextafter(exact,2*exact)}){
                for(int cap:{0,1,7,2000000,2147483647}){
                    const auto batch=ugkwp::injectionBatch(available,mass,cap);
                    CHECK(batch.count>=0 && batch.count<=cap && batch.remaining>=0);
                    const long double accepted=static_cast<long double>(batch.count)*mass;
                    const long double delta=static_cast<long double>(available)-accepted;
                    const long double tol=std::numeric_limits<long double>::epsilon()*available;
                    CHECK(delta>=-tol && (batch.count==cap || delta<=mass+tol));
                    CHECK(std::abs(batch.remaining-delta)<=std::numeric_limits<R>::epsilon()*std::abs(delta)+tol);
                    if(batch.count>1){
                        const R deferred=ugkwp::injectionRemainder(available,mass,batch.count/2);
                        CHECK(deferred>=batch.remaining && deferred<=available);
                    }
                }
            }
        }
    }
}

int main() {
    injectionInventory();
    surfaceComposition<1>();surfaceComposition<2>();surfaceComposition<3>();surfaceComposition<5>();
    packing();pores<1>();pores<2>();pores<3>();pores<5>();
    std::cout<<std::setprecision(9)<<"contracts fp="<<8*sizeof(R);
    thermalSolid();relaxation();policy();transport();wall();wallResistance();boundaries();diagnosticBuckets();parabolic();
    std::cout<<" checks="<<checks<<" PASS\n";
}

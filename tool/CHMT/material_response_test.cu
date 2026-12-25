// Compile against the materialized CHMT tree for each precision.
#include "materials/ImplicitMaterialBalance.H"
#include "materials/Thermodynamics.H"
#include "materials/MaterialFaceTransport.H"
#include "materials/GasShearErosion.H"
#include "gpu/Buffer.H"
#include <algorithm>
#include <cstdlib>
#include <iostream>

using namespace chmt;
using namespace chmt::implicitMaterial;
namespace {
bool checkGeometryTolerance(){
    using P=PhysicalReal;
    const P eps=std::numeric_limits<P>::epsilon();
    const P floor=sizeof(P)<sizeof(Real)?32*eps:0;
    P residual=0,limit=0;
    if(closeEnough(P(1),P(1)-64*eps,0,0,&residual,&limit))return false;
    if(residual!=64*eps||limit!=floor)return false;
    if(!closeEnough(P(1)-floor,P(1),0,0,&residual,&limit))return false;
    if(residual!=-floor||limit!=floor)return false;
    if(!closeEnough(P(2),P(2.25),P(.125),P(.125),&residual,&limit))return false;
    return residual==P(-.25)&&limit==P(.40625);
}
bool checkDenseSweep(){
    PhysicsConfig p{};
    p.meshMotion.policy=MeshMotionPolicy::CoupledRecessionThermalExpansion;
    p.enableReactions=false;
    p.condensed[0].rho=1000;
    const Real volumes[]{1.,1.};
    MaterialPrimitive phases[2]{};
    for(Real ale:{-.125,.125}){
        const Real rho=ale<0?800:900;
        const PhysicalReal dt=.25;
        SolidQ flux{};flux.condensed[0]=PhysicalReal(-rho*ale/dt);
        Face f{0,1,0};
        f.transfer[0]=dt*flux.condensed[0];
        Amount left{},right{};left[0]=800-f.transfer[0];right[0]=900+f.transfer[0];
        DenseSweep a,b;
        PhysicalReal residual=0;
        if(updateMass(f,left,&right,volumes,p,phases,flux,MaterialFaceTransport{},
            0,0,0,ale,dt,false,false,residual,a,&b))return false;
        if(residual!=0||a.current!=ale||a.current!=-b.current||a.reference!=-b.reference)return false;
        if(transportedPorosity(0,.8,(left[0]-800)/1000.,1,1+ale,true,1e-10,a)!=0)return false;
        if(transportedPorosity(0,.9,(right[0]-900)/1000.,1,1-ale,true,1e-10,b)!=0)return false;
        if(transportedPorosity(0,.9,(right[0]-900)/1000.,1,1-ale*.9,true,1e-10,b)==0)return false;
    }
    return true;
}

struct Sample {
    Real x,retained,temperature,mass,porosity,energy,darcy,erosion,stress,strain;
};
__global__ void advance(const PhysicsConfig* configs,Sample* samples){
    const int i=threadIdx.x;
    const auto& p=configs[i];
    const auto& law=p.constitutive;
    constexpr PhysicalReal volume=.002,dt=.25;
    Amount m{};m[0]=1;const Amount initial=m;
    auto base=inventory(m);base.energy=600000;base.porosity=.5;
    PhysicalReal progress[Nr]{};
    MaterialPrimitive w{};SolidQ q{};MaterialCaloric cal{};
    // Fixed energy. Endothermic products lower the reaction temperature.
    for(int it=0;it<30;++it){
        const PhysicalReal t=it?w.temperature:600;
        PhysicalReal residual=0;
        if(!updateReactions(m,progress,volume,t,p,dt,residual)
            ||prepareCell(m,initial,t,volume,volume,p,base,q,cal,w,i))return;
        q.energy=base.energy;
        if(!recoverMaterial(q,volume,p,w))return;
    }
    const Real x=conversion(law,q);
    for(int j=0;j<Nc;++j)q.condensed[j]*=PhysicalReal(.25);
    const GasShearLaw shear{100,2,2};
    samples[i]={x,conversion(law,q),w.temperature,m[0]+m[1]+m[Nc],w.porosity,
        cal.energy(w.temperature),seriesPermeability(1,4,1,3),
        shearMassOnBareArea(shear,95,1,600,0,1,1,shearStrengthRatio(law,q)),
        poreStress(law,3000),volumetricEigenstrain(law,x,0,0)};
}
}
int main(){
    if(!checkGeometryTolerance()){std::cerr<<"geometry tolerance failure\n";return 1;}
    if(!checkDenseSweep()){std::cerr<<"dense donor-volume failure\n";return 1;}
    std::vector<PhysicsConfig> host(6);
    for(int i=0;i<6;++i){
        auto& p=host[i];p.enableReactions=true;p.nReactions=1;p.gasConductivity=.05;
        p.meshMotion.policy=i<2?MeshMotionPolicy::Static:i<4?
            MeshMotionPolicy::ThermalExpansion:MeshMotionPolicy::CoupledRecessionThermalExpansion;
        for(auto& c:p.condensed){c.rho=1000;c.cp0=1000;c.Tmin=1;c.Tmax=6000;c.conductivity=10;}
        p.condensed[1].conductivity=2;
        for(auto& s:p.species){s.R=300;s.cp0=1300;s.Tmin=1;s.Tmax=6000;}
        p.condensed[1].e0=p.species[0].e0=i%2?100000:0;
        auto& r=p.reactions[0];r.activationEnergy=6000*universalGasConstant;r.A=std::exp(10.);
        r.condensedNu[0]=-1;r.condensedNu[1]=.6;r.gasNu[0]=.4;r.order[0]=1;
        auto& law=p.constitutive;law.virgin=0;law.carbon=1;law.charYield=.6;
        law.charShearStrengthRatio=.5;law.volumetricShrinkage=.1;
        law.biotCoefficient=.6;law.referencePorePressure=1000;
    }
    CudaFault fault;Buffer<PhysicsConfig> p;Buffer<Sample> out;
    std::vector<Sample> values(host.size());
    if(!p.upload(host,fault)||!out.upload(values,fault))return 2;
    advance<<<1,6>>>(p.data(),out.data());
    if(cudaGetLastError()!=cudaSuccess||!out.download(values,nullptr))return 3;
    // Backward Euler: x/(1-x)=0.25 exp(10-6000/T), T=600-e0*x/1000.
    for(int i=0;i<6;++i){
        const double x=i%2?.15977847392365:.2;
        const auto& v=values[i];
        const double tol=sizeof(PhysicalReal)==4?3e-6:1e-10;
        auto check=[&](double got,double expected){
            if(!(std::abs(got-expected)<=tol*std::max(1.,std::abs(expected)))){
                std::cerr<<"case "<<i<<" got "<<got<<" expected "<<expected<<"\n";
                std::exit(1);
            }
        };
        check(v.x,x);check(v.retained,x);check(v.temperature,600-(i%2)*100*x);
        check(v.mass,1);check(v.porosity,.5+.2*x);check(v.energy,600000);
        check(v.darcy,16./7);check(v.erosion,2*std::pow(.95/(1-.5*x)-1,2));
        check(v.stress,1200);check(v.strain,-.1*x);
    }
    std::cout<<"PASS GPU constitutive response FP"<<8*sizeof(PhysicalReal)<<"\n";
}

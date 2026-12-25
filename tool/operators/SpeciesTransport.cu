#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "gasTransport/SpeciesDiffusion.H"
#include "gasTransport/PositiveInventory.H"
#include <iostream>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace {
using R=GpuReal;
constexpr int cases=32771;
constexpr R eps=std::numeric_limits<R>::epsilon();

void checked(cudaError_t status){
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition,const char* what,int i){
    if(!condition)throw std::runtime_error(std::string(what)+" at "+std::to_string(i));
}

template<int N> struct Output {
    R y[N],face[N],gradient[N],jump[N],d[N],j[N],flux[N],h,t,rho,nut,energy,recovered,scale;
    int valid;
};

template<int N>
__global__ void exercise(Output<N>* results){
    using namespace ugkwp;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cases)return;
    Output<N> v{};
    SpeciesThermoData<R> species[N]{};
    R c[3*N],partial[2*N]{},slope[N],sum=0;
    v.rho=R(0.125)+R(i%110)/R(8);
    v.t=R(202+(i*31)%4011);
    v.nut=R(i%41)*R(1e-6);
    for(int k=0;k<N;++k){
        species[k].coefficientOffset=3*k;
        species[k].minTemperature=R(1);species[k].maxTemperature=R(6000);
        species[k].molarMass=R(.024)+R(.002)*R(k);
        c[3*k]=R(1200+64*k);c[3*k+1]=R(k+1)/R(64);c[3*k+2]=R(65536-8192*k);
        v.d[k]=R(k+1)*R(1e-5);
        v.gradient[k]=R(((i+1)*(k+3))%81-40)/R(11);
        v.y[k]=R((37*i+101*k)%521+1);
        if(k!=i%N&&i%4==0)v.y[k]=i%8==0?R(0):R(1e-16);
        sum+=v.y[k];
        slope[k]=R(((17*i+1)*(k+3))%701-350)/R(113);
    }
    const SpeciesThermoView<R,N> table{species,c,3*N};
    for(int k=0;k<N;++k)partial[2*k]=v.rho*(v.y[k]/sum);
    bool ok=mixtureMassFractionsFromDensities<R,N>(partial,v.rho,R(64)*eps,v.y,nullptr,2);
    const int selected=largestSpecies(v.y);
    limitSpeciesSlope(v.y,selected,slope,v.face);
    if constexpr(N>1) {
        const int major=i%N,minor=(i+1)%N;
        R centre[N]{},change[N]{},face[N]{};
        centre[major]=R(1);
        centre[minor]=eps/R(8);
        change[minor]=-eps/R(16);
        const R full=limitSpeciesSlope(centre,major,change,face);
        ok=ok&&full==R(1)&&face[minor]==eps/R(16);
        change[minor]=-eps/R(4);
        const R cut=limitSpeciesSlope(centre,major,change,face);
        ok=ok&&cut==std::nextafter(R(.5),R(0))&&face[minor]>=0&&face[minor]<eps*eps;
    }
    closeSpeciesTotal(v.gradient,selected,R(0));
    R mobility[N];
    ok=ok&&correctedSpeciesDiffusion(v.y,v.gradient,v.rho,v.d,v.nut,R(.75),v.t,table,v.j,v.h,mobility);
    ok=ok&&projectedDiffusionStep(v.y,mobility,v.j,R(.125),v.jump);
    const R flow=R(i%23-11)/R(17);
    for(int k=0;k<N;++k)v.flux[k]=v.face[k]*flow+v.j[k];
    closeSpeciesTotal(v.flux,largestSpecies(v.face),flow);
    R cp;
    ok=ok&&(evaluateMixtureEnergy(v.y,v.t,table,v.energy,cp)==ThermoStatus::Success);
    ThermoInversionControls<R> controls;
    controls.relativeEnergyTolerance=R(8)*eps;
    controls.relativeTemperatureTolerance=R(8)*eps;
    v.recovered=R(3700);
    ok=ok&&(invertMixtureEnergy(v.y,v.energy,table,controls,v.recovered)==ThermoStatus::Success);

    v.scale=R(1);
    for(int k=0;k<N;++k){
        const R donor=v.flux[k]>0?v.y[k]:v.y[N-1-k];
        const R bound=inventoryOutflowScale(donor,R(.125),R(.25),std::fabs(v.flux[k]),6);
        v.scale=std::min(v.scale,bound);
    }
    const int carrier=i%N;
    PureSpeciesStencil support{carrier};
    const bool trace=i%7==0;
    support.observeOther(trace?std::numeric_limits<R>::min():R(0));
    const int corner[]={carrier,support.carrier,(carrier+1)%N};
    v.valid=ok&&PureSpeciesStencil::matches(corner,0,1)==!trace
        &&PureSpeciesStencil::matches(corner,0,2)==(N==1)
        &&!PureSpeciesStencil::matches(nullptr,0,1)
        &&!PureSpeciesStencil::matches(corner,0,-1);
    results[i]=v;
}

template<int N>
void verify(){
    Output<N>* device=nullptr;
    std::vector<Output<N>> results(cases);
    checked(cudaMalloc(&device,results.size()*sizeof(Output<N>)));
    exercise<N><<<(cases+127)/128,128>>>(device);
    checked(cudaGetLastError());
    checked(cudaMemcpy(results.data(),device,results.size()*sizeof(Output<N>),cudaMemcpyDeviceToHost));
    checked(cudaFree(device));
    long double worst=0,peak=0;
    int limited=0,opposing=0;
    for(int i=0;i<cases;++i){
        const auto& v=results[i];
        require(v.valid,"invalid operator result",i);
        long double sumY=0,sumFace=0,sumJ=0,raw=0,total=0,energy=0,h=0,scaleH=0,scaleJ=0;
        const long double t=v.t;
        for(int k=0;k<N;++k){
            require(v.y[k]>=0&&v.y[k]<=1&&v.face[k]>=0&&v.face[k]<=1,"outside simplex",i);
            sumY+=v.y[k];sumFace+=v.face[k];sumJ+=v.j[k];total+=v.flux[k];
            const long double a=-v.rho*(v.d[k]+v.nut/.75L)*v.gradient[k];
            raw+=a;scaleJ+=std::abs(a);
            const long double hk=(1200+64*k)*t+(k+1)*t*t/128+(65536-8192*k);
            energy+=v.y[k]*(hk-8.31446261815324L*t/(.024L+.002L*k));
            if(v.flux[k]>0&&i%23<11)++opposing;
            const long double transfer=.25L*v.scale*v.flux[k];
            require(.125L*v.y[k]-transfer>=0&&.125L*v.y[N-1-k]+transfer>=0,"negative donor after paired flux",i);
        }
        for(int k=0;k<N;++k){
            const long double a=-v.rho*(v.d[k]+v.nut/.75L)*v.gradient[k];
            const long double j=a-v.y[k]*raw;
            require(std::abs(j-v.j[k])<=32*eps*scaleJ,"diffusion law",i);
            const long double m=v.rho*(v.d[k]+v.nut/.75L);
            require(m*std::abs(8.L*v.jump[k]+v.gradient[k])<=32*N*eps*scaleJ,"inverse diffusion",i);
            const long double hk=(1200+64*k)*t+(k+1)*t*t/128+(65536-8192*k);
            h+=hk*j;scaleH+=std::abs(hk)*scaleJ;
        }
        require(std::abs(sumY-1)<=N*eps&&std::abs(sumFace-1)<=N*eps,"composition closure",i);
        require(std::abs(sumJ)<=N*eps*scaleJ,"diffusion mass",i);
        require(std::abs(h-v.h)<=16*eps*scaleH,"diffusion enthalpy",i);
        require(std::abs(total-(i%23-11)/17.L)<=4*N*eps,"convective mass",i);
        require(std::abs(v.energy-energy)<=8*N*eps*std::abs(energy),"mixture calorics",i);
        require(std::abs(t-v.recovered)<=48*eps*t,"energy inversion",i);
        require(v.scale>=0&&v.scale<=1,"donor scale",i);
        limited+=v.scale<1;worst=std::max(worst,std::abs(sumJ));peak=std::max(peak,std::abs(t-v.recovered));
    }
    require(limited>0&&(N==1||opposing>0),"inactive test",N);
    std::cout<<"transport fp="<<8*sizeof(R)<<" N="<<N<<" limited="<<limited<<" opposing="<<opposing
             <<" max_abs_sumJ="<<double(worst)<<" max_abs_dT="<<double(peak)<<" PASS\n";
}
}

int main(){
    using namespace ugkwp;
    R y[]={R(.5),R(.25),R(.25)},mobility[]={R(1),R(0),R(2)},residual[]={R(1),R(-1),R(0)},step[3]{};
    require(!projectedDiffusionStep(y,mobility,residual,R(1),step),"zero component mobility",0);
    const R tiny=std::numeric_limits<R>::min(),huge=std::numeric_limits<R>::max();
    for(R m:{tiny,R(1),huge}){
        const R bound=inventoryOutflowScale(m/R(2),m,m,m,6);
        require(bound<=R(.5)&&bound>R(.4999),"scaled products",0);
        require(inventoryOutflowScale(m,m,m,m/R(2),6)==1,"unlimited products",0);
        const R rest=inventoryAfterExchange(m,m,m,m/R(2),m,6);
        require(rest<=R(.5)&&rest>R(.4999),"wall reservation",0);
        require(inventoryAfterExchange(m/R(2),m,m,m,m,6)<0,"infeasible wall debit",0);
    }
    R f[3]{},bad[3]={R(.2),R(-.1),R(.9)};
    require(!mixtureMassFractionsFromDensities<R,3>(bad,R(1),64*eps,f),"negative input",0);
    bad[1]=R(.1);
    require(!mixtureMassFractionsFromDensities<R,3>(bad,R(1),64*eps,f),"inconsistent input",0);
    verify<1>();verify<2>();verify<3>();verify<5>();
}

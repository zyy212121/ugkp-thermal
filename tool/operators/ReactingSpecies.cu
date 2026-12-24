// A -> B in a fixed gas pore with inert tracers. Check the actual reactor,
// including storage conversion, failure atomicity and both volume stages.
#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "operators/advanceGasChemistryKernel.cuh"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using R=GpuReal;
using namespace ugkwp;
constexpr R eps=std::numeric_limits<R>::epsilon();
constexpr int count=257;

template<int N> struct Cell {
    int nCells=1;
    GasSpeciesState<R,N> gasSpecies;
    ugkp::diagnostics::DeviceContext* diagnostics=nullptr;
    R *rho,*rhoE,*rhoUx,*rhoUy,*rhoUz,*gasVolumeFraction;
};

struct Result {
    R before,after,second,sum,inert;
    int status;
    bool valid;
};

template<int N>
__global__ void exercise(Result* out,ugkp::diagnostics::DeviceContext* reports) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=count)return;
    constexpr int A=N-2,B=N-1;
    R v=R(0.000001)*(1+i%19);
    R open=R(i%13+1)/R(13),rho=R(1.25),zero=0;
    R q[N]{},basis[N]{},c[3*N]{};
    SpeciesThermoData<R> spec[N]{};
    for(int k=0;k<N;++k) {
        spec[k].coefficientOffset=3*k;
        spec[k].minTemperature=1;
        spec[k].maxTemperature=6000;
        spec[k].molarMass=R(0.025);
        c[3*k]=1200;
    }
    basis[A]=-1;basis[B]=1;
    if constexpr(N>2)q[0]=R(.671);
    const R inert=N>2?q[0]:0;
    q[A]=R(.25)+R(i%32)/R(256);
    q[B]=(rho-inert)-q[A];
    const R initial=q[A];
    GasReactionData<R> rx;
    rx.highRate.preExponential=1000;
    rx.reactantCount=1;rx.productCount=1;
    GasStoichTerm<R> a{A,1},b{B,1};
    Cell<N> s;
    int flag=0;
    auto& m=s.gasSpecies;
    m.mode=GasMode::MixtureChemistry;
    m.thermo={spec,c,3*N};
    m.mechanism={&rx,1,&a,1,&b,1,nullptr,0,basis,1,R(101325)};
    m.chemistryControls.thermo.relativeEnergyTolerance=8*eps;
    m.chemistryControls.thermo.relativeTemperatureTolerance=8*eps;
    m.chemistryControls.relativeTolerance=R(64)*eps;
    m.chemistryControls.absoluteMassFractionTolerance=eps;
    m.rho=q;m.cellStatus=&flag;
    R energy=0,cap=0;
    bool ok=evaluateMixtureEnergy(q,R(750),m.thermo,energy,cap)==ThermoStatus::Success;
    const R energy0=energy;
    s.diagnostics=reports+i;
    s.rho=&rho;s.rhoE=&energy;s.rhoUx=s.rhoUy=s.rhoUz=&zero;
    s.gasVolumeFraction=&open;
    const R dt=R(1+(i%29))*R(1e-5);
    if(i==0)open=R(0);
    if(i==1)open=R(1.1);
    if(i==2)q[B]=-eps;
    if(i==3)q[B]+=R(.1);
    if(i==4)v=-v;
    if(i==5)rho=-rho;
    const R original=q[B];
    bool evaluated=false;
    ChemistryStatus first=advanceGasChemistryCellWithVolumes(s,0,dt,&v,false,&evaluated);
    const bool fatal=ugkp::diagnostics::hasFatal(s.diagnostics);
    if(i<6) {
        ok=ok&&!evaluated&&fatal&&!first&&q[A]==initial&&q[B]==original&&energy==energy0;
        out[i]={initial,q[A],q[A],0,0,int(first.code),ok};return;
    }
    ok=ok&&first&&evaluated&&!fatal&&!flag;
    const R middle=q[A];
    open=R(1)/(1+i%7);
    v*=R(.875);
    auto second=advanceGasChemistryCellWithVolumes(s,0,dt,&v,false,&evaluated);
    ok=ok&&second&&evaluated&&!ugkp::diagnostics::hasFatal(s.diagnostics)&&!flag;
    R sum=0;
    for(int k=0;k<N;++k){
        sum+=q[k];
        ok=ok&&q[k]>=0&&(k>=A||q[k]==(k==0?inert:R(0)));
    }
    ok=ok&&energy==energy0&&rho==R(1.25)&&zero==R(0);
    out[i]={initial,middle,q[A],sum,inert,!first?int(first.code):int(second.code),ok};
}

void checked(cudaError_t status) {
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
template<int N> void run(){
    std::vector<Result> host(count);
    Result* data=nullptr;
    ugkp::diagnostics::DeviceContext* reports=nullptr;
    checked(cudaMalloc(&data,count*sizeof(Result)));
    checked(cudaMalloc(&reports,count*sizeof(*reports)));
    checked(cudaMemset(reports,0,count*sizeof(*reports)));
    exercise<N><<<(count+63)/64,64>>>(data,reports);
    checked(cudaGetLastError());
    checked(cudaMemcpy(host.data(),data,count*sizeof(Result),cudaMemcpyDeviceToHost));
    checked(cudaFree(data));checked(cudaFree(reports));
    for(int i=0;i<count;++i){
        const auto& x=host[i];
        // Independent stability function of the two-stage L-stable SDIRK.
        const long double g=1-1/std::sqrt(2.L),z=(1+i%29)*.01L;
        const long double r=(1-(1-2*g)*z)/((1+g*z)*(1+g*z));
        if(!x.valid||(i>=6&&(std::abs(x.after-x.before*r)>32*eps
            ||std::abs(x.second-x.before*r*r)>64*eps||std::abs(x.sum-1.25)>4*eps))){
            std::cerr<<"cell "<<i<<" status "<<x.status<<" before "<<x.before
                     <<" after "<<x.after<<" second "<<x.second<<" sum "<<x.sum<<'\n';
            throw std::runtime_error("reactor pore balance");
        }
    }
    std::cout<<"reactor fp="<<sizeof(R)*8<<" N="<<N<<" states="<<count<<" PASS\n";
}
}
int main(){
    GasCapabilityRequest config;
    config.mode=GasMode::MixtureChemistry;
    config.particleCoupling=true;
    if(validateGasCapabilities(config))throw std::runtime_error("unpaired chemistry accepted");
    config.pairedMixtureParticleCoupling=true;
    if(!validateGasCapabilities(config))throw std::runtime_error("coupled chemistry rejected");
    config.movingGeometry=true;
    if(validateGasCapabilities(config))throw std::runtime_error("missing moving pore closure accepted");
    config.residentParticleGeometry=true;
    if(!validateGasCapabilities(config))throw std::runtime_error("moving pore closure rejected");
    run<2>();run<3>();run<5>();
}

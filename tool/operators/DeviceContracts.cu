// Exercise the same arithmetic on the host and in a CUDA graph. The device
// owns both adjacent cells' copies of each paired face. No performance gate.
#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "gasBoundary/Resident.cuh"
#include "gasNumerics/TransportStability.H"
#include "gasNumerics/GpuSstAlgebra.cuh"
#include "GpuPairedParticleHeat.H"
#include "GpuParticleCaloric.H"
#include "GpuParticleThermalConsumers.H"
#include "wall/ParticleContactBudget.H"
#include "wall/ParticleSpreadEligibility.H"
#include "wall/GpuOwnerWallHeat.H"
#include <cmath>
#include <iostream>
#include <vector>
#include <stdexcept>
using R=GpuReal;
struct Result {
    R donor, left, right, co, heat, balance, resistance, omegaProduction;
    int valid;
};

__host__ __device__ Result evaluate(int i) {
    using namespace ugkwp::transport;
    using namespace ugkp::contact;
    const R w=R(i%251)/R(250);
    const R mass=R((i%19)+1)*R(1.e-10);
    const R dt=R(1.e-8)*(1+i%1031);
    const R out=R(1+i%31);
    const R scale[]={implicitDonor<R>(R(.25),R(50),R(30),R(1e-9),dt,R(1.e-6),out), w};
    const R flux=i%2?out:-out;
    const R left=directedFlux(flux,0,1,scale);
    const R right=directedFlux(-flux,1,0,scale);
    const auto e=interpolateEddy<R>(w,R(.01),R(.07),R(850),R(2100),R(.9));
    const R g=conductance<R>(R(.0001),R(.05),e,R(700),R(1),R(3.e-5),R(2000));
    const R co=combinedCourant<R>(R(.45),R(.45),dt,g,mass);
    const R temperature=R(300+((i*13)%3600));
    const R wall=interfaceTemperature(R(700+i%2901),R(700),R(685+i%31));
    const R radius=R(1.e-6)*(1+i%17);
    const R lens=lensConductance(radius,w*R(.39)*radius,R(.05)*radius,R(.2),R(ugkp::spreadLensRatio));
    const R parcel=R(1.e-7);
    auto t=ugkwp::ParticleThermalCarry<R>{temperature,0};
    const ugkwp::ParticleCaloric law{};
    const auto h=ugkwp::publishGapThermalHeat(t,wall,mass,parcel,lens*dt,R(300),R(5000),law);
    const R particle=parcel*((law.enthalpy(t.temperature)-law.enthalpy(temperature))+t.specificEnthalpyResidual);
    const double age=double(i%17)*.013;
    const R r=Foam::gpuThermal::contactConductanceIntegral(R(1),R(1),age,age+dt,
        R(1.e-6),R(.0001)*w,R(2000),true,(i&1)?R(.0001):R(0));
    const auto c=ugkwp::defaultSstCoefficientsT<R>();
    const auto source=ugkwp::sstSplitSources<R>(R(1),R(2),R(10),w,R(.15),R(1000),R(900),w,R(.8),R(5),c);
    const bool valid=h.valid && left==-right && scale[0]>=0 && scale[0]<=1
        && h.wallEnergy*(temperature-wall)>=0 && std::isfinite(r) && r>0;
    return {scale[0],left,right,co,h.wallEnergy,particle+h.wallEnergy,r,source.omegaProduction,valid};
}

__global__ void runCases(Result* results,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)results[i]=evaluate(i);
}
static void checked(cudaError_t status) {
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
static bool closeEnough(R x,R y) {
    return std::isfinite(x) && std::isfinite(y) &&
        std::abs(x-y)<=128*GPU_REAL_EPSILON*std::max(std::abs(x),std::abs(y));
}
__global__ void testBoundary(ugkp::boundary::View v,int* result) {
    const auto* w=ugkp::boundary::wedgeForFace(v,threadIdx.x);
    int mask=0;
    if(w) {
        R x=0,y=1,z=0;
        w->rotate(x,y,z);
        const R sign=threadIdx.x<=2?1:-1;
        if(x==0 && y==R(.8) && z==sign*R(.6))mask|=1;
        if(v.noSwirl) {
            w->mirrorMean(x,y,z);
            if(x==0 && y==R(.8) && z==0)mask|=2;
        }
    }
    if(v.faces && ugkp::boundary::evaluate(v,0,4,0)==R(32))mask|=4;
    result[threadIdx.x]=mask;
}

static void deviceBoundaries(cudaStream_t stream) {
    using namespace ugkp::boundary;
    Definition def;
    def.faces.resize(6);def.noSwirl=true;
    def.terms={Term::polynomial(2,2)};
    def.functions={{FunctionKind::Polynomial,Bounds::Clamp,0,1,0}};
    for(int side:{1,-1}) {
        WedgePatch w;
        w.begin=side>0?1:3;w.count=2;
        for(int f=w.begin;f<w.begin+w.count;++f)def.faces[f].geometry=1;
        w.axis[0]=side;w.centreNormal[2]=side;
        w.faceTransform[0]=1;
        w.faceTransform[4]=w.faceTransform[8]=R(.8);
        w.faceTransform[5]=-side*R(.6);w.faceTransform[7]=side*R(.6);
        def.wedges.push_back(w);
    }
    Resident holder;std::string error;
    int* result=nullptr;checked(cudaMalloc(&result,6*sizeof(int)));
    for(int stage=0;stage<3;++stage) {
        if((stage==1)==holder.configure(def,stream,error))
            throw std::runtime_error("unexpected boundary configuration status: "+error);
        testBoundary<<<1,6,0,stream>>>(holder.view(),result);
        checked(cudaGetLastError());
        checked(cudaStreamSynchronize(stream));
        int host[6];checked(cudaMemcpy(host,result,sizeof(host),cudaMemcpyDeviceToHost));
        for(int i=0;i<6;++i)
            if(host[i]!=(stage<2 && i>=1 && i<=4?7:4))
                throw std::runtime_error("wedge device view or reconfiguration failed");
        if(stage==0)def.wedges[1].count=-1; // rejection retains the live program
        else {def.wedges.clear();def.noSwirl=false;}
    }
    checked(cudaFree(result));
}

int main() {
    constexpr int n=65539;
    std::vector<Result> host(n);
    Result* ptr=nullptr;
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    checked(cudaMalloc(&ptr,n*sizeof(Result)));
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    deviceBoundaries(stream);
    checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    runCases<<<(n+127)/128,128,0,stream>>>(ptr,n);
    checked(cudaGetLastError());
    checked(cudaStreamEndCapture(stream,&graph));
    checked(cudaGraphInstantiateWithFlags(&executable,graph,0));
    checked(cudaGraphLaunch(executable,stream));
    checked(cudaStreamSynchronize(stream));
    checked(cudaMemcpy(host.data(),ptr,n*sizeof(Result),cudaMemcpyDeviceToHost));
    checked(cudaGraphExecDestroy(executable)); checked(cudaGraphDestroy(graph));
    checked(cudaStreamDestroy(stream)); checked(cudaFree(ptr));
    for(int i=0;i<n;++i) {
        const auto a=evaluate(i), b=host[i];
        // Compare heat to the resolution of the stored enthalpy in each
        // precision. The FP32 carry preserves sub-ULP heat on both sides.
        if (!a.valid || !b.valid || !closeEnough(a.donor,b.donor)
            || !closeEnough(a.left,b.left) || !closeEnough(a.co,b.co)
            || !closeEnough(a.resistance,b.resistance)
            || !closeEnough(a.omegaProduction,b.omegaProduction)
            || std::abs(b.balance)>R(8)*GPU_REAL_EPSILON*std::abs(b.heat)
            || std::abs(a.heat-b.heat)>R(8)*GPU_REAL_EPSILON) {
            std::cerr<<"case "<<i<<" valid "<<a.valid<<" "<<b.valid
                <<" balance "<<b.balance<<" heat "<<a.heat<<" "<<b.heat
                <<" resistance "<<a.resistance<<" "<<b.resistance<<"\n";
            return 1;
        }
    }
    std::cout<<"device fp="<<8*sizeof(R)<<" cases="<<n<<" PASS\n";
}

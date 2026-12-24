#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "gasBoundary/Resident.cuh"
#include "Diagnostics.H"
#include "gasNumerics/TransportStability.H"
#include "gasNumerics/GpuSstAlgebra.cuh"
#include "gasNumerics/CompressibleWallFunction.H"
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
    const R scale[]={implicitDonor<R>(R(.25),R(50),R(30),R(1e-9),R(2e-9),dt,R(1.e-6),out), w};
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
    const R floor=R(1e-8), floorAfter=floor*R(2);
    const R zero=excessFlux(flux*floor,flux,floor);
    const R atBound=advanceExcess(floor,R(0),R(0),floor,floorAfter,dt,R(.7),R(3),zero);
    R p=R(.5),d=R(2);
    const bool stiff=i%2;
    const R hstep=stiff?R(1):R(.25);
    explicitStageSource(R(1),R(.125),hstep,p,d);
    const R predicted=advanceExcess(R(1),p,d,R(.125),R(.125),hstep,R(1),hstep,R(0));
    const bool stage=stiff?(d==R(2)&&predicted==R(.5)):(d==0&&predicted==R(.625));
    const R a=R(1+i%17901)*R(.001);
    const R b=R(1+i%10107)*R(.005);
    const R weight=i%3==0?R(.25):(i%3==1?R(.5):R(2)/R(3));
    const R blended=stageBlend(a,b,weight);
    const bool interpolation=stageBlend(a,a,weight)==a
        && blended>=fmin(a,b) && blended<=fmax(a,b);
    const bool valid=interpolation && stage && atBound==floorAfter && h.valid && left==-right && scale[0]>=0 && scale[0]<=1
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
        if(stage==0)def.wedges[1].count=-1;
        else {def.wedges.clear();def.noSwirl=false;}
    }
    checked(cudaFree(result));
}

__global__ void wallGrid(int* failures,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const R speed=R(1+i%101)*R(49);
    const R distanceCoeff=R(100)*(1+(i/101)%103);
    const R gas=R(170)+R((i/103)%61)*R(35);
    const bool fixed=bool(i&1);
    const R pr=R(1.23), pt=R(.714), mu=R(1.17e-4), cp=R(1113);
    const auto law=CompressibleWallFunction::evaluate({
        speed,distanceCoeff,R(8.43),mu,mu*cp/pr,cp,pt,R(.41),R(9.8),
        R(298),gas,ugkpwall::jayatillekeThermalYPlus(pr/pt),fixed},
        64,R(32)*GPU_REAL_EPSILON);
    if(!law.thermal.valid || !(fabs(law.residual)<=R(32)*GPU_REAL_EPSILON)
        || !(law.momentum.uTau>0) || (fixed?law.wallTemperature!=R(298):law.thermal.heatFlux!=0))
        atomicAdd(failures,1);
}

static void deviceWall(int n) {
    int* ptr=nullptr; int failures=0;
    checked(cudaMalloc(&ptr,sizeof(int)));
    checked(cudaMemset(ptr,0,sizeof(int)));
    wallGrid<<<(n+127)/128,128>>>(ptr,n);
    checked(cudaGetLastError());
    checked(cudaMemcpy(&failures,ptr,sizeof(int),cudaMemcpyDeviceToHost));
    checked(cudaFree(ptr));
    if(failures)throw std::runtime_error("wall root failure count "+std::to_string(failures));
}

__global__ void manyWarnings(ugkp::diagnostics::DeviceContext* d,int size) {
    using namespace ugkp::diagnostics;
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<unsigned(size)&&i%17!=7) {
        const auto r=makeRecord(Code::AccuracyResidual,i&1?2623:2624,27,0,EntityKind::Cell,
            i,(i>>1)&1,i&4?-1.e-15:1.e-15,2.e-15,2.e-15);
        recordWarning(d+((i>>3)&1),r);
    }
}
static void deviceWarnings(int n) {
    using namespace ugkp::diagnostics;
    DeviceContext* d=nullptr;DeviceContext cpu[2]{},gpu[2]{};
    checked(cudaMalloc(&d,sizeof(cpu)));checked(cudaMemset(d,0,sizeof(cpu)));
    manyWarnings<<<(n+94)/95,95>>>(d,n);checked(cudaGetLastError());
    checked(cudaMemcpy(gpu,d,sizeof(cpu),cudaMemcpyDeviceToHost));
    checked(cudaFree(d));
    for(int i=0;i<n;++i)if(i%17!=7) {
        const auto r=makeRecord(Code::AccuracyResidual,i&1?2623:2624,27,0,EntityKind::Cell,
            i,(i>>1)&1,i&4?-1.e-15:1.e-15,2.e-15,2.e-15);
        recordWarning(cpu+((i>>3)&1),r);
    }
    for(int k=0;k<2;++k)for(unsigned i=0;i<warningCategoryCount;++i) {
        const auto& x=gpu[k].warnings[i];
        if(x.count!=cpu[k].warnings[i].count || (x.count && warningIndex(x.sample)!=i))
            throw std::runtime_error("warning counts lost during warp aggregation");
    }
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
    deviceBoundaries(stream);deviceWarnings(n);
    deviceWall(n);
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

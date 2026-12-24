// Exercise the same arithmetic on the host and in a CUDA graph. The device
// owns both adjacent cells' copies of each paired face. No performance gate.
#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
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
int main() {
    constexpr int n=65539;
    std::vector<Result> host(n);
    Result* ptr=nullptr;
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    checked(cudaMalloc(&ptr,n*sizeof(Result)));
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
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

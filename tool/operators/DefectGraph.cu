// Small mesh adapter around the actual graph node sequence. Only the
// supplied face conductance and ring topology are synthetic. Compare with
// a separate extended-precision finite-volume assembly on the host.
#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "gpu/ParabolicStorage.cuh"
#include "gasNumerics/TransportStability.H"
#include "gasTransport/GasGeometryValidation.H"
#include "gasTransport/GasPoreGeometry.H"
#include "gasTransport/GasPseudoTime.H"
#include "operators/gasStencilDiagnostics.cuh"
#include <array>
#include <cmath>
#include <algorithm>
#include <vector>
#include <iostream>
#include <stdexcept>

using Scalar=GpuReal;
using namespace ugkwp::transport;
using Diag=ugkp::diagnostics::DeviceContext;
constexpr int capacity=4099;
using Wide=long double;
using Row=std::array<Wide,6>;
static Wide worstFlux=0;
struct Cells {
    int nCells,nFaces,nInternalFaces;
    Diag* diagnostics;
    const int* facePeriodicPair=nullptr;
    int faceOwner[2*capacity],faceNeighbour[2*capacity];
    int cellPlaneStart[capacity],cellPlaneCount[capacity],cellFaceId[3*capacity];
    Scalar faceWeight[2*capacity],gasVolumeFraction[capacity];
    Scalar rho[capacity],V[capacity],Ux[capacity],Uy[capacity],Uz[capacity],
        rhoE[capacity],k[capacity],omega[capacity],g[capacity];
    Scalar gasPhiRho[2*capacity],gasPhiRhoUx[2*capacity],gasPhiRhoUy[2*capacity],
        gasPhiRhoUz[2*capacity],gasPhiRhoE[2*capacity],sstPhiRhoK[2*capacity],
        sstPhiRhoOmega[2*capacity];
    struct { bool enabled; Scalar *oldVolume,*newVolume; } gasGeometry;
    ugkwp::GasResidentInterval gasResidentInterval{};
    std::array<Scalar*,6> fluxes() {
        return {gasPhiRhoUx,gasPhiRhoUy,gasPhiRhoUz,gasPhiRhoE,sstPhiRhoK,sstPhiRhoOmega};
    }
};
struct Host {
    DefectView<Scalar> transportScratch;
    Policy transportPolicy;
    Cells* deviceState;
    cudaStream_t gasCaptureStream;
    int nCells,nInternalFaces,fixedCellBlockThreads=96,fixedFaceBlockThreads=128;
};
__device__ bool isPeriodicFace(const Cells&,int) {return false;}
__device__ bool gasCoupledFaceStorageAvailable(const Cells&,int) {return true;}
__device__ int coupledFaceNeighbour(const Cells& s,int f) {return s.faceNeighbour[f];}
__device__ Scalar gasDiffusiveConductance(const Cells& s,int f,int,int) {return s.g[f];}
template<class V>
__device__ void gasCellPhysicalDiagnostic(const Cells& s,int c,unsigned op,
    ugkp::diagnostics::Code code,V value) {
    using namespace ugkp::diagnostics;
    recordFatal(s.diagnostics,makeRecord(code,2620,op,0,EntityKind::Cell,c,-1,double(value)));
}

#define GPU_OPERATOR_REAL Scalar
#define GPU_OPERATOR_TIME double
#include "operators/GasParabolicCorrection.inc"
#undef GPU_OPERATOR_REAL
#undef GPU_OPERATOR_TIME

static void check(cudaError_t rc) {
    if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));
}
static void require(bool ok,const char* msg) { if(!ok)throw std::runtime_error(msg); }

static Wide opening(const Cells& s,int f) {
    const auto a=s.gasVolumeFraction[s.faceOwner[f]];
    if(f>=s.nInternalFaces)return a;
    const Wide w=s.faceWeight[f];
    return w*a+(1-w)*s.gasVolumeFraction[s.faceNeighbour[f]];
}

static void initialize(Cells& s,int n,int mode,DefectView<Scalar> w) {
    using S=Scalar;
    s.nCells=n;s.nInternalFaces=n;s.nFaces=2*n;
    s.gasGeometry={mode==1,s.V,s.V};
    s.gasResidentInterval.active=true;
    s.gasResidentInterval.dt=.1875;
    for(int c=0;c<n;++c) {
        const int next=(c+1)%n;
        s.faceOwner[c]=c%2?c:next;
        s.faceNeighbour[c]=c%2?next:c;
        s.faceOwner[c+n]=c;s.faceNeighbour[c+n]=-1;
        s.cellFaceId[3*c]=c;s.cellFaceId[3*c+1]=(c+n-1)%n;s.cellFaceId[3*c+2]=c+n;
        s.cellPlaneStart[c]=3*c;s.cellPlaneCount[c]=3;
        s.rho[c]=S(1+c%13*.013);s.V[c]=S(.93+c%3*.07);
        s.gasVolumeFraction[c]=S(.72+c%9*.025);
        s.faceWeight[c]=S(.24+c%7*.08);s.faceWeight[c+n]=S(1);
        s.Ux[c]=S(.7+.02*(c%6));s.Uy[c]=S(-.15-.08*(c%8));s.Uz[c]=S(c%9*.05);
        s.k[c]=S(.35);s.omega[c]=S(1.21);s.rhoE[c]=S(4.5)*s.rho[c];
        s.g[c]=mode==2?S(1.5*parabolic::Scheme::bound()):mode==3?S(10*parabolic::Scheme::bound()):(mode==1 && c%29==1?S(7):S(.08));
    }
    auto flux=s.fluxes();
    for(int f=0;f<2*n;++f) {
        s.gasPhiRho[f]=S((f%17-8)*.125);
        for(int j=0;j<6;++j)flux[j][f]=S(((j+2)*f%31-15)*.03125);
    }
    std::vector<DefectRate<S>> rate(n);
    for(int c=0;c<n;++c) {
        const int l=(c+n-1)%n;
        rate[c]={S(opening(s,c)*s.g[c]+opening(s,l)*s.g[l]),S(1.37)};
    }
    check(cudaMemcpy(w.rate,rate.data(),n*sizeof(rate[0]),cudaMemcpyHostToDevice));
    check(cudaMemcpy(w.edge,s.g,n*sizeof(S),cudaMemcpyHostToDevice));
}

// Advance all cells, including those outside the compacted support, with
// explicit assembly of each conservative face pair. Evaluate the same
// polynomial by a three-term recurrence independent of the flux kernel's
// ordered roots. A product in sorted root order can amplify roundoff.
static std::vector<Row> oracle(Cells& s,bool adaptive,int& count) {
    constexpr Wide dt=.1875;
    const int n=s.nCells;
    auto flux=s.fluxes();
    std::vector<Row> rhs(n),x(n),action(n),result(2*n);
    std::vector<Wide> diagonal(n),weight(n),scale(n),dm(n);
    for(int f=0;f<2*n;++f) {
        const int i=s.faceOwner[f],j=s.faceNeighbour[f];
        const Wide a=opening(s,f);
        if(j>=0) {diagonal[i]+=a*s.g[f];diagonal[j]+=a*s.g[f];}
        const Wide mass=a*s.gasPhiRho[f];
        dm[i]-=mass;if(j>=0)dm[j]+=mass;
        for(int k=0;k<6;++k) {
            result[f][k]=flux[k][f];
            const Wide value=a*result[f][k];
            rhs[i][k]-=value;if(j>=0)rhs[j][k]+=value;
        }
    }
    for(int i=0;i<n;++i) {
        scale[i]=dt/(Wide(s.rho[i])*s.gasVolumeFraction[i]*s.V[i]);
        const Wide available=1-(adaptive?1.37*scale[i]:.5);
        weight[i]=std::max(Wide(0),1-available/(scale[i]*diagonal[i]));
        auto& b=rhs[i];
        b[0]-=dm[i]*s.Ux[i];b[1]-=dm[i]*s.Uy[i];b[2]-=dm[i]*s.Uz[i];
        b[3]-=dm[i]*Wide(s.rhoE[i])/s.rho[i]+b[0]*s.Ux[i]+b[1]*s.Uy[i]+b[2]*s.Uz[i];
        b[4]-=dm[i]*s.k[i];b[5]-=dm[i]*s.omega[i];
        for(auto& value:b)value*=scale[i];
    }
    auto g=[&](int f) {
        return s.g[f]*std::max(weight[s.faceOwner[f]],weight[s.faceNeighbour[f]]);
    };
    count=0;
    for(int c=0;c<n;++c)count+=weight[c]>0||weight[(c+1)%n]>0||weight[(c+n-1)%n]>0;
    const int degree=parabolic::Scheme::stages;
    const Wide bound=parabolic::Scheme::bound();
    // F=I-A/D, z=1+1/D. Form x_n=(T_n(z)I-T_n(F))/(I+A) b
    // without an inverse. The final solution is x_n/T_n(z).
    const Wide z=1+1/bound;
    Wide d0=1,d1=z;
    std::vector<Row> previous(n);
    for(int c=0;c<n;++c)for(int k=0;k<6;++k)x[c][k]=rhs[c][k]/bound;
    for(int m=1;m<degree;++m) {
        std::fill(action.begin(),action.end(),Row{});
        for(int f=0;f<n;++f) {
            const int i=s.faceOwner[f],j=s.faceNeighbour[f];
            for(int k=0;k<6;++k) {
                const Wide a=opening(s,f)*g(f)*(x[i][k]-x[j][k]);
                action[i][k]+=a;action[j][k]-=a;
            }
        }
        for(int c=0;c<n;++c)for(int k=0;k<6;++k) {
            const Wide next=2*(x[c][k]+(d1*rhs[c][k]-scale[c]*action[c][k])/bound)-previous[c][k];
            previous[c][k]=x[c][k];
            x[c][k]=next;
        }
        const Wide d2=2*z*d1-d0;
        d0=d1;d1=d2;
    }
    for(auto& row:x)for(auto& component:row)component/=d1;
    for(int f=0;f<n;++f) {
        const int i=s.faceOwner[f],j=s.faceNeighbour[f];
        const Wide sum[]={Wide(s.Ux[i])+s.Ux[j],Wide(s.Uy[i])+s.Uy[j],Wide(s.Uz[i])+s.Uz[j]};
        for(int k=0;k<6;++k) {
            const Wide a=g(f)*(x[i][k]-x[j][k]);
            result[f][k]+=a;
            if(k<3)result[f][3]+=.5*a*sum[k];
        }
    }
    return result;
}

static void exercise(Host h,bool fresh) {
    cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
    check(cudaStreamBeginCapture(h.gasCaptureStream,cudaStreamCaptureModeThreadLocal));
    check(parabolic::correct(&h,1.,fresh));
    check(cudaStreamEndCapture(h.gasCaptureStream,&graph));
    check(cudaGraphInstantiateWithFlags(&exec,graph,0));
    auto& s=*h.deviceState;
    for(int mode:{0,1,2,1,0,3}) {
        *s.diagnostics={};
        initialize(s,h.nCells,mode,h.transportScratch);
        int expected=0;
        const auto answer=mode==3?std::vector<Row>():oracle(s,h.transportPolicy.diffusionWeight>0,expected);
        check(cudaGraphLaunch(exec,h.gasCaptureStream));
        check(cudaStreamSynchronize(h.gasCaptureStream));
        if(mode==3) {
            require(s.diagnostics->fatalClaim && s.diagnostics->firstFatal.sourceSiteId==2627,
                "excess diffusion number must stop the graph");
            continue;
        }
        require(!s.diagnostics->fatalClaim,"unexpected diagnostic");
        int actual=0;
        check(cudaMemcpy(&actual,h.transportScratch.count,sizeof(int),cudaMemcpyDeviceToHost));
        require(expected==actual,"wrong active set");
        std::vector<int> indices(actual);
        if(actual)check(cudaMemcpy(indices.data(),h.transportScratch.cells,actual*sizeof(int),cudaMemcpyDeviceToHost));
        std::sort(indices.begin(),indices.end());
        require(std::adjacent_find(indices.begin(),indices.end())==indices.end(),"repeated cell");
        auto flux=s.fluxes();
        for(int f=0;f<s.nFaces;++f) {
            require(s.gasPhiRho[f]==Scalar((f%17-8)*.125),"mass changed");
            for(int k=0;k<6;++k) {
                const auto value=flux[k][f];
                if(f>=s.nInternalFaces||!actual)require(value==answer[f][k],"untouched flux changed");
                else {
                    const Wide error=std::abs(value-answer[f][k]);
                    if(error>128*GPU_REAL_EPSILON)
                        std::cerr<<"mode="<<mode<<" face="<<f<<" component="<<k
                            <<" absolute error="<<error<<" eps="<<error/GPU_REAL_EPSILON<<"\n";
                    require(error<=128*GPU_REAL_EPSILON,"face correction");
                    worstFlux=std::max(worstFlux,error);
                }
            }
        }
    }
    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));
}

int main() {
    ugkp::gpu::ParabolicStorage storage;
    Cells* cells=nullptr;Diag* diag=nullptr;cudaStream_t stream=nullptr;
    check(cudaMallocManaged(&cells,sizeof(Cells)));check(cudaMallocManaged(&diag,sizeof(Diag)));
    *cells={};cells->diagnostics=diag;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(int n:{17,capacity,311}) {
        auto w=storage.prepare(n,n,96);
        w.gridLimit=2; // force grid-stride execution with excess active cells
        exercise({w,{.45,true,true},cells,stream,n,n},true);
        exercise({w,{.45,true,true},cells,stream,n,n},false);
        exercise({w,{0,true,true},cells,stream,n,n},false);
    }
    check(cudaStreamDestroy(stream));check(cudaFree(diag));check(cudaFree(cells));
    std::cout<<"defect fp="<<8*sizeof(Scalar)<<" max_flux_error="<<worstFlux<<" graph replays=54 PASS\n";
}

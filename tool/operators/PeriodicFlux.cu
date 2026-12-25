#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "gasTransport/GasGeometryValidation.H"
#define GPU_OPERATOR_REAL GpuReal
#include "operators/periodicFaceFlux.cuh"
#undef GPU_OPERATOR_REAL
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using R=GpuReal;
constexpr int inside=4099, boundary=277, total=inside+boundary;
constexpr int pairs=131, cells=2, block=96;
using Diag=ugkp::diagnostics::DeviceContext;

void check(cudaError_t e) {
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok,const char* why) {
    if(!ok)throw std::runtime_error(why);
}

template<int N> struct State {
    static constexpr int nFaces=total,nInternalFaces=inside,nCells=cells;
    Diag* diagnostics;
    int* facePeriodicPair;
    int faceOwner[total],partner[total];
    R gasPhiRho[total],gasPhiRhoUx[total],gasPhiRhoUy[total],gasPhiRhoUz[total],gasPhiRhoE[total];
    R sstPhiRhoK[total],sstPhiRhoOmega[total],partial[N*cells],speciesFlux[N*total];
    ugkwp::GasSpeciesState<R,N> gasSpecies;
    auto fields() {
        std::array<R*,7+N> result{gasPhiRho,gasPhiRhoUx,gasPhiRhoUy,gasPhiRhoUz,gasPhiRhoE,
            sstPhiRhoK,sstPhiRhoOmega};
        for(int k=0;k<N;++k)result[7+k]=speciesFlux+k*total;
        return result;
    }
};

template<int N> void verify() {
    State<N>* s;
    Diag* diag;
    check(cudaMallocManaged(&s,sizeof(*s)));
    check(cudaMallocManaged(&diag,sizeof(*diag)));
    *s={};*diag={};
    s->diagnostics=diag;
    s->facePeriodicPair=s->partner;
    s->gasSpecies.mode=ugkwp::GasMode::MixtureFrozen;
    s->gasSpecies.rho=s->partial;
    s->gasSpecies.flux=s->speciesFlux;
    for(auto& m:s->partial)m=1;
    const auto fields=s->fields();
    for(int i=0;i<total;++i) {
        s->partner[i]=-1;
        for(int k=1;k<N+7;++k)fields[k][i]=R((i*17+k*23)%67-31)/32;
        for(int k=7;k<N+7;++k)fields[0][i]+=fields[k][i];
    }
    for(int i=0;i<pairs;++i) {
        const int f=inside+i,g=total-i-1;
        s->partner[f]=g;s->partner[g]=f;s->faceOwner[g]=1;
    }
    const int last=total-1;
    for(int k=7;k<N+7;++k)fields[k][inside]=fields[k][last]=0;
    fields[0][inside]=fields[0][last]=fields[7][last]=1;
    fields[7][inside]=R(1)+std::numeric_limits<R>::epsilon();
    std::vector<R> expected;
    for(auto* field:fields)
        for(int i=0;i<total;++i) {
            const int j=s->partner[i];
            expected.push_back(j<0?field[i]:R(.5)*(field[i]-field[j]));
        }
    expected[7*total+inside]=expected[7*total+last]=0;

    constexpr int grid=(boundary+block-1)/block;
    for(int step=0;step<2;++step) {
        enforcePeriodicGasFluxAntisymmetryKernel<<<grid,block>>>(s);
        enforcePeriodicSstFluxAntisymmetryKernel<<<grid,block>>>(s);
        check(cudaDeviceSynchronize());
        require(!diag->fatalClaim,"periodic pass rejected valid fields");
        std::size_t index=0;
        for(auto* field:fields)
            for(int i=0;i<total;++i)
                require(field[i]==expected[index++],"wrong pair, sign or write outside periodic faces");
    }
    s->facePeriodicPair=nullptr;
    enforcePeriodicGasFluxAntisymmetryKernel<<<grid,block>>>(s);
    check(cudaDeviceSynchronize());
    require(diag->fatalClaim,"missing pair storage went unnoticed");
    check(cudaFree(diag));
    check(cudaFree(s));
}
}

int main() {
    verify<1>();verify<2>();verify<3>();verify<5>();
    R flux[]{R(-3),R(2),R(1)},state[]{R(1),R(0),R(1),R(1),R(1),R(1)};
    const R eps=std::numeric_limits<R>::epsilon();
    const R limit=ugkwp::speciesFluxTolerance<3>(R(0),R(6));
    require(!ugkwp::reconcileSpeciesFlux(flux,8*eps,limit,state,2,0,1),"empty donor");
    require(flux[0]==-3,"rejected correction changed flux");
    require(!ugkwp::reconcileSpeciesFlux(flux,R(1),limit,state,2,1,0),"large residual");
    require(ugkwp::reconcileSpeciesFlux(flux,8*eps,limit,state,2,1,0),"roundoff correction");
    require(flux[0]+flux[1]+flux[2]==8*eps,"incomplete closure");
    std::cout<<"periodic gas and SST fp="<<8*sizeof(R)<<" pairs="<<pairs<<" N=1,2,3,5 PASS\n";
}

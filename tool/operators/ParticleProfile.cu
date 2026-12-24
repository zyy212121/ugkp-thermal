#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "gasTransport/GasBuildConfig.H"
#include "GpuOperatorContract.cuh"
#include <cmath>
#include <iostream>
#include <stdexcept>

#define GPU_OPERATOR_THERMAL 0
using R=GpuReal;
constexpr int slots=32768;
struct Frame {
    bool valid=true;
    int nodes=2;
    R stretch=1,distance=1,temperature=300;
    R normal[3]{0,0,1},tangent[2][3]{{1,0,0},{0,1,0}},wallU[2]{2,0};
};
struct ParticleGasDynamicsState {
    static constexpr int exchangeFields=4;
    int2 wallPlanes[1]{};
    R faceProfile[14]{300,400,2,2,0,0,0,300,400,2,2,0,0,0};
    struct {
        int kind[3]{0,2,2},layers=1;
        int* faceSlot;
        R* history;
        Frame* frame;
    } flow;
    R* exchangeScratch;
};
struct DeviceState {
    int nInternalFaces=1,nFaces=3,cellPlaneStart[1]{},cellPlaneCount[1]{3},cellFaceId[3]{0,1,2};
    int particleCapacity=slots;
    double px[1]{},py[1]{},pz[1]{};
    R pd[1]{R(1)/16},particleDiameterFallback=1,deltaCoeffs[3]{0,1,1},TgasMin=1;
    R *puxOld,*puyOld,*puzOld;
    struct { R temperature=500,ux=10,uy=4,uz=6; } couplingPrimitive[1];
    ParticleGasDynamicsState particleDynamics;
};

__device__ R finiteOr(R x,R y) {return isfinite(x)?x:y;}
__device__ R clampMin(R x,R y) {return fmax(x,y);}
__device__ R clampRange(R x,R a,R b) {return fmax(a,fmin(b,x));}
__device__ double facePlaneDistance(const DeviceState&,int p,double x,double y,double) {return p==1?-x:-y;}
#include "wall/ParticleGasProfile.cuh"
#include "operators/ParticleExchangeCache.cuh"

template<bool write> __global__ void exercise(R* storage,int* errors)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=slots)return;
    const int walls=(i>>6)&3;
    const bool profile=i&256,drag=i&512,missing=i&1024,badFrame=i&2048,badSlope=i&4096;
    const R h=R(1+(i&63))/32,rate=R((i>>13)&3)/4;
    DeviceState s{};
    Frame frame;
    int faceSlot[3]{-1,0,0};
    constexpr int stride=ugkwp::compiledGasSpecies+4;
    R history[2*stride]{};
    history[stride]=8;history[stride+1]=4;history[stride+2]=200;
    s.px[0]=(walls>1?2:1)*(h-1./32);
    s.py[0]=h-1./32;
    auto& d=s.particleDynamics;
    if(walls==0)d.flow.kind[1]=0;
    if(walls<2)d.flow.kind[2]=0;
    d.wallPlanes[0]=particleWallPlaneIndices(s,0,true,false);
    d.flow.faceSlot=missing?nullptr:faceSlot;
    d.flow.history=history;
    d.flow.frame=&frame;
    frame.valid=!badFrame;
    if(badSlope)d.faceProfile[2]=d.faceProfile[9]=-1;
    s.puxOld=storage;s.puyOld=storage+slots;s.puzOld=storage+2*slots;
    d.exchangeScratch=storage+3*slots;
    const bool layer=walls && profile && !missing && !badFrame;
    const R factor=!walls?R(1):layer?fmin(h,R(1)):badSlope?R(1):fmin(2*h,R(1));
    const R T=300+200*factor;
    const R u=drag?2+8*factor:10,v=drag?4*factor:4,w=drag?6*factor:6;
    const bool fromWall=drag && factor<1;
    const R lambda=rate*((drag && !profile)?factor:R(1));
    ExchangeResponse a{};
    bool ok=true;
    if constexpr(write)
    {
        const auto hit=nearestParticleGasWall(s,0,0);
        const auto cell=particleCouplingGas(s,0);
        ParticleSeenGas gas;
        if(profile)
            gas=drag?ParticleWallLayerProfileGas::seenAt<true>(s,0,0,cell,hit)
                    :ParticleWallLayerProfileGas::seenAt<false>(s,0,0,cell,hit);
        else
            gas=drag?ParticleWallSublayerGas::seenAt<true>(s,0,0,cell,hit)
                    :ParticleWallSublayerGas::seenAt<false>(s,0,0,cell,hit);
        ok=walls?(hit.face==(walls>1 && h>R(1)/32?2:1) && hit.height==h):hit.face<0;
        ok=ok && gas.T==T && gas.ux==u && gas.uy==v && gas.uz==w && gas.wallDrag==fromWall;
        a.drag=rate;a.lambda=profile?rate:rate*gas.sublayerWeight;a.wallDrag=gas.wallDrag;
        a.dx=rate*gas.ux;a.dy=rate*gas.uy;a.dz=rate*gas.uz;
        a.seenT=gas.T;a.heat=R(i);
        mobileExchangeView(s,i).store(a,s,0);
    }
    else
    {
        mobileExchangeView(s,i).load(a,s,0);
        ok=a.drag==rate && a.lambda==lambda && a.decay==rate*(2-rate) && !signbit(a.drag);
        ok=ok && a.dx==rate*u && a.dy==rate*v && a.dz==rate*w && a.seenT==T && a.heat==R(i);
        ok=ok && (a.wallDrag || a.lambda==a.drag);
        ok=ok && a.wallDrag==fromWall && a.useFluxDrift(1)==(!fromWall && rate>0) && !a.useFluxDrift(0);
    }
    if(!ok)atomicAdd(errors+(write?0:1),1);
}

static void check(cudaError_t result)
{
    if(result!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(result));
}

int main()
{
    R* storage;
    int *errors,counts[2];
    check(cudaMalloc(&storage,7*slots*sizeof(R)));
    check(cudaMalloc(&errors,sizeof(counts)));
    check(cudaMemset(errors,0,sizeof(counts)));
    exercise<true><<<slots/128,128>>>(storage,errors);
    check(cudaGetLastError());
    exercise<false><<<slots/128,128>>>(storage,errors);
    check(cudaGetLastError());
    check(cudaMemcpy(counts,errors,sizeof(counts),cudaMemcpyDeviceToHost));
    check(cudaFree(storage));check(cudaFree(errors));
    std::cout<<"wall samples="<<slots<<" sampling errors="<<counts[0]<<" exchange errors="<<counts[1]<<'\n';
    return counts[0] || counts[1];
}

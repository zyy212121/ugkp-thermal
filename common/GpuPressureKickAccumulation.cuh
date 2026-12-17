#pragma once
#include "GpuPressureUnsortedAlgebra.cuh"
#include "GpuPressureConvexAlgebra.cuh"
#include "GpuParticleExecutionContext.H"
#include "ParticleResidentInterval.H"

template<int Width>
__device__ __forceinline__ PressureReal pressureLocalConvexScale
(const DeviceState& s,int c,PressureTime dt,int lane)
{
    const PressureReal rho=s.momRhoP[c],px=s.momRhoUPx[c],py=s.momRhoUPy[c],pz=s.momRhoUPz[c],e=s.momRhoEP[c];
    if(!finiteDevice(rho)||rho<0||!finiteDevice(px)||!finiteDevice(py)||!finiteDevice(pz)||!finiteDevice(e)||e<0
       ||!finiteDevice(s.V[c])||s.V[c]<=0||!finiteDevice(s.cellLength[c])||s.cellLength[c]<=0
       ||!finiteDevice(s.thetaMin)||s.thetaMin<0||!finiteDevice(s.pressureKickFraction)||s.pressureKickFraction<0
       ||!finiteDevice(s.epsSMin)||s.epsSMin<0||!finiteDevice(s.rhoSolid)||s.rhoSolid<=0)
    {return 0;}
    if(rho==0)
    {
        return 0;
    }
    const PressureReal configuredFloor=PressureReal(1.5)*rho*s.thetaMin;
    const auto initial=pressure_convex::initialState(rho,px,py,pz,e,configuredFloor);
    if(!initial.valid){return 0;}
    if(rho<=s.epsSMin*s.rhoSolid)return 0;
    const int count=s.cellPlaneCount[c],start=s.cellPlaneStart[c];
    if(count<0||start<0){return 0;}
    const PressureReal maxDU=s.pressureKickFraction*PressureReal(s.cellLength[c])/PressureReal(dt);
    const PressureReal factor=PressureReal(dt)/PressureReal(s.V[c]);
    if(!finiteDevice(maxDU)||!finiteDevice(factor)){return 0;}
    PressureReal lambda=1;
    for(int j=lane;j<count;j+=Width)
    {
        const int f=s.cellFaceId[start+j];
        if(f<0||f>=s.nFaces||(s.faceOwner[f]!=c&&s.faceNeighbour[f]!=c))
        {return 0;}
        const PressureReal sign=s.faceOwner[f]==c?PressureReal(1):PressureReal(-1);
        const PressureReal weightInverse=PressureReal(count);
        const PressureReal dx=-factor*sign*s.solidPressurePhiMomX[f]*weightInverse;
        const PressureReal dy=-factor*sign*s.solidPressurePhiMomY[f]*weightInverse;
        const PressureReal dz=-factor*sign*s.solidPressurePhiMomZ[f]*weightInverse;
        const PressureReal de=-factor*sign*s.solidPressurePhiEnergy[f]*weightInverse;
        const auto face=pressure_convex::limitFacePrepared(rho,px,py,pz,e,initial,maxDU,dx,dy,dz,de);
        if(!face.valid){return 0;}
        lambda=fmin(lambda,face.beta);
    }
    return lambda;
}

template<class Scratch,int Width>
__global__ void accumulateCollisionalPressureKickByCellKernel
(DeviceState* sp,PressureTime requestedKickDt,bool initialiseMoments)
{
    static_assert(Width>0 && Width<32 && (Width&(Width-1))==0);
    const int lane=threadIdx.x%Width;
    const int c=blockIdx.x*(blockDim.x/Width)+threadIdx.x/Width;
    DeviceState& s=*sp;
    if(c>=s.nCells)return;
    if(!lane && initialiseMoments)Scratch::initialise(s,c);
    const auto dt=ugkwp::particleResidentStepDt(s,requestedKickDt);
    PressureReal scale=pressureLocalConvexScale<Width>(s,c,dt,lane);
    if constexpr(Width>1)
    {
        const unsigned mask=((1u<<Width)-1)<<(threadIdx.x%warpSize-lane);
        #pragma unroll
        for(int offset=Width/2;offset;offset/=2)
            scale=fmin(scale,__shfl_down_sync(mask,scale,offset,Width));
    }
    if(!lane)s.pressureKickScale[c]=scale;
}

template<class Scratch>
inline cudaError_t launchPressureKickScale
(DeviceState* s,PressureTime dt,int grid,int block,bool initialiseMoments)
{
    constexpr int width=8;
    const auto stream=ugkp::gpu::particleRecordingStream(s);
    const int groupsPerSM=s->reception.maxThreadsPerMultiprocessor/width;
    if(grid<=s->multiprocessorCount && block>0 && block%width==0
       && s->nCells>0 && s->nCells<=groupsPerSM*s->multiprocessorCount)
    {
        const int cellsPerBlock=block/width;
        const int groups=(s->nCells-1)/cellsPerBlock+1;
        accumulateCollisionalPressureKickByCellKernel<Scratch,width>
            <<<groups,block,0,stream>>>(s->deviceState,dt,initialiseMoments);
    }
    else
        accumulateCollisionalPressureKickByCellKernel<Scratch,1>
            <<<grid,block,0,stream>>>(s->deviceState,dt,initialiseMoments);
    return cudaGetLastError();
}

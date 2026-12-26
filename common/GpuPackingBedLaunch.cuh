#pragma once
#include "GpuPackingBedSchedule.cuh"

__device__ inline void recordPackingBedHit(DeviceState& s,int i,int plane,GPU_OPERATOR_TIME remaining)
{
    auto& r=s.reception;
    const int c=s.cellFaceNeighbor[plane];
    r.bucket[1+GpuTaskCursor{r.bedActive}.reserve()]=i;
    r.next[i]=plane;
    r.bedRemaining[i]=remaining;
    addPackingMassGroup(&r.bed[c].incoming,c,s.pm[i]);
}

__global__ void advancePackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    const auto& r=s.reception;
    const int count=*r.bedActive;
    for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.x)
    {
        const int i=r.bucket[1+k], p=r.next[i], c=s.pCellId[i];
        const double dt=r.bedRemaining[i];
        if (!(dt>0)) continue;
        const double nx=s.planeNx[p], ny=s.planeNy[p], nz=s.planeNz[p];
        const double vx=s.pux[i], vy=s.puy[i], vz=s.puz[i];
        const double outward=fmax(0.,vx*nx+vy*ny+vz*nz);
        const double dx=dt*(vx-outward*nx),dy=dt*(vy-outward*ny),dz=dt*(vz-outward*nz);
        const double x=s.px[i], y=s.py[i], z=s.pz[i];
        int other=-1;
        GPU_OPERATOR_GEOMETRY t=1;
        segmentEndpointInside(s,c,x,y,z,x+dx,y+dy,z+dz,other,t);
        if (other>=0) t*=1.-1.e-9;
        const double a=x+t*dx, b=y+t*dy, d=z+t*dz;
        if (pointInsideCell(s,c,a,b,d))
        {
            s.px[i]=a; s.py[i]=b; s.pz[i]=d;
        }
    }
}

__global__ void closePackingBedKernel(DeviceState* sp)
{
    if (!blockIdx.x && !threadIdx.x) *sp->reception.bedActive=0;
}

template<bool Pressure=false>
inline cudaError_t settlePackingBed(DeviceState* s,cudaStream_t stream,GpuTime requestedDt=0)
{
    if (!s->reception.bedActive || s->particleWorkGrid<=0) return cudaSuccess;
    const int block=s->particleBlockThreads, cellGrid=(s->nCells+block-1)/block;
    measurePackingBedKernel<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    void* args[]={&s->deviceState,&requestedDt};
    e=cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(solvePackingBedKernel<Pressure>),
        dim3(s->reception.bedGrid[Pressure]),dim3(packingBedThreads),args,0,stream);
    if (e!=cudaSuccess) return e;
    applyPackingBedKernel<Pressure><<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    if constexpr (!Pressure)
    {
        advancePackingBedKernel<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
    }
    clearPackingBedKernel<<<cellGrid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    closePackingBedKernel<<<1,1,0,stream>>>(s->deviceState);
    return cudaGetLastError();
}

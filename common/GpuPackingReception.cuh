#pragma once
#include "ParticleResidentInterval.H"

template<bool SommerfeldEnabled,bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&,int,GPU_OPERATOR_TIME);

// Store an upper bound on the mass of whole parcels. The rounding direction
// also applies to releases following rejection and to a failed inlet allocation.
__device__ inline bool modifyPackingMass(double* value, double amount, double limit)
{
    auto* bits=reinterpret_cast<unsigned long long*>(value);
    auto old=atomicCAS(bits,0ULL,0ULL);
    for (;;)
    {
        const double mass=__dadd_ru(__longlong_as_double(old),amount);
        if (!(mass<=limit)) return false;
        const auto seen=atomicCAS(bits,old,__double_as_longlong(mass));
        if (seen==old) return true;
        old=seen;
    }
}

__device__ inline double packingMassLimit(const DeviceState& s,int c)
{
    return __dmul_rd(__dmul_rd(double(s.rhoSolid),double(s.packingFraction)),double(s.V[c]));
}

__device__ inline bool reservePackingInlet(DeviceState& s,int c,double mass)
{
    return !s.reception.mass || modifyPackingMass(s.reception.mass+c,mass,packingMassLimit(s,c));
}

__device__ inline void cancelPackingInlet(DeviceState& s,int c,double mass)
{
    if (s.reception.mass) modifyPackingMass(s.reception.mass+c,-mass,std::numeric_limits<double>::infinity());
}

template<bool Project>
__global__ void clearPackingReception(DeviceState* sp)
{
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    s.reception.mass[c]=0;
    s.reception.queue[1+s.nCells+c]=0;
    if constexpr (!Project) s.reception.head[c]=0;
    if constexpr (Project)
    {
        s.reception.head[c]=-1;
        if (c==0) s.reception.queue[0]=0;
    }
}

__global__ void markPackingInlets(DeviceState* sp)
{
    auto& s=*sp;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<s.nBoundarySources)
    {
        const int c=s.sourceCell[j];
        if (c>=0 && c<s.nCells) atomicExch(s.reception.head+c,1);
    }
}

// Native FP64 scatter avoids serial CAS retries at dense receivers. Each
// downward rounding loses less than one ulp of the final positive sum.
// Count only those additions and seal the upper bound before any decisions.
__device__ inline void addPackingInventory(DeviceState& s,int i,int c)
{
    const double m=s.pm[i];
    if (!(m>0) || !isfinite(m))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,39613,39,0,
            EntityKind::Particle,i,c,m));
        return;
    }
    const double old=atomicAdd(s.reception.mass+c,m);
    if (__dadd_ru(old,m)!=__dadd_rn(old,m)) atomicAdd(s.reception.queue+1+s.nCells+c,1);
}

template<bool Project>
__global__ void inventoryPackingFlights(DeviceState* sp,GPU_OPERATOR_TIME requestedDt)
{
    auto& s=*sp;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    const auto dt=ugkwp::particleResidentStepDt(s,requestedDt);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        if constexpr (!Project)
            if (!s.reception.head[c]) continue;
        int destination=c;
        if constexpr (Project)
        {
            const int cached=s.reception.freeFlightsReady
                ? s.reception.next[i] : ugkp::PackingReception::retrace;
            destination=cached==ugkp::PackingReception::retrace
                ? trackOneParticleLocalFaceWalk<false,true>(s,i,dt) : cached;
            s.reception.next[i]=-1;
            if (destination<0) continue;
            if (destination!=c) s.reception.next[i]=atomicExch(s.reception.head+destination,i);
        }
        addPackingInventory(s,i,destination);
    }
}

template<bool Project>
__global__ void sealPackingInventory(DeviceState* sp)
{
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    int& flag=s.reception.queue[1+s.nCells+c];
    const double sum=s.reception.mass[c];
    if (!isfinite(sum))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::NonFinite,39614,39,0,EntityKind::Cell,c,-1,sum));
        return;
    }
    if (flag)
    {
        const double ulp=nextafter(sum,std::numeric_limits<double>::infinity())-sum;
        s.reception.mass[c]=__dadd_ru(sum,__dmul_ru(double(flag),ulp));
    }
    flag=0;
    if constexpr (!Project) return;
    if (s.reception.head[c]<0 || s.reception.mass[c]<=packingMassLimit(s,c)) return;
    s.reception.queue[1+s.nCells+c]=1;
    s.reception.queue[1+atomicAdd(s.reception.queue,1)]=c;
}

// All unconstrained flights are initially admitted, including counterflow
// between full cells. A veto returns the whole parcel to its original cell,
// which can in turn require another veto. Only queued receivers are visited;
// each flight can be revoked once, providing a finite bound without a cutoff.
__global__ void resolvePackingReceivers(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    if (threadIdx.x || blockIdx.x) return;
    r.freeFlightsReady=false;
    int count=r.queue[0];
    int* pending=r.queue+1;
    int* onQueue=pending+s.nCells;
    while (count)
    {
        const int c=pending[--count];
        onQueue[c]=0;
        const double limit=packingMassLimit(s,c);
        while (r.head[c]>=0 && r.mass[c]>limit)
        {
            const int i=r.head[c],donor=s.pCellId[i];
            const double parcel=s.pm[i];
            r.head[c]=r.next[i];
            r.next[i]=ugkp::PackingReception::denied;
            r.mass[c]=__dsub_ru(r.mass[c],parcel);
            r.mass[donor]=__dadd_ru(r.mass[donor],parcel);
            if (!onQueue[donor] && r.head[donor]>=0 && r.mass[donor]>packingMassLimit(s,donor))
            {
                onQueue[donor]=1;
                pending[count++]=donor;
            }
        }
    }
}

template<bool Project>
inline cudaError_t preparePackingReception(DeviceState* s,GPU_OPERATOR_TIME dt,cudaStream_t stream)
{
    if (!s->reception.mass || s->particleWorkGrid<=0) return cudaSuccess;
    const int block=s->particleBlockThreads, grid=(s->nCells+block-1)/block;
    clearPackingReception<Project><<<grid,block,0,stream>>>(s->deviceState);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    if constexpr (!Project)
    {
        if (!s->nBoundarySources) return cudaSuccess;
        const int inletGrid=(s->nBoundarySources+block-1)/block;
        markPackingInlets<<<inletGrid,block,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
    }
    inventoryPackingFlights<Project><<<s->particleWorkGrid,block,0,stream>>>(s->deviceState,dt);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    sealPackingInventory<Project><<<grid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if constexpr (Project)
    {
        if (e!=cudaSuccess) return e;
        resolvePackingReceivers<<<1,1,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
    }
    return e;
}

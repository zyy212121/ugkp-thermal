#pragma once
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"

template<bool SommerfeldEnabled,bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&,int,GPU_OPERATOR_TIME);

// Store an upper bound on the mass of whole parcels. The rounding direction
// also applies to releases following rejection and to a failed inlet allocation.
__device__ inline bool modifyPackingMass(double* value, double amount, double limit, double* updated=nullptr)
{
    auto* bits=reinterpret_cast<unsigned long long*>(value);
    auto old=atomicCAS(bits,0ULL,0ULL);
    for (;;)
    {
        const double mass=__dadd_ru(__longlong_as_double(old),amount);
        if (!(mass<=limit)) return false;
        const auto seen=atomicCAS(bits,old,__double_as_longlong(mass));
        if (seen==old)
        {
            if (updated) *updated=mass;
            return true;
        }
        old=seen;
    }
}

__device__ inline double packingMassLimit(const DeviceState& s,int c)
{
    return __dmul_rd(__dmul_rd(double(s.rhoSolid),double(s.packingFraction)),double(s.V[c]));
}

template<class State,class Real>
__device__ inline void collidePackingBed(State& s,int i,int receiver,Real nx,Real ny,Real nz)
{
    double ub[3]={0,0,0};
    const double rho=double(s.momRhoP[receiver]);
    if (rho>0 && isfinite(rho))
    {
        ub[0]=double(s.momRhoUPx[receiver])/rho;
        ub[1]=double(s.momRhoUPy[receiver])/rho;
        ub[2]=double(s.momRhoUPz[receiver])/rho;
    }
    const double n[3]={double(nx),double(ny),double(nz)};
    const double u[3]={double(s.pux[i]),double(s.puy[i]),double(s.puz[i])};
    const double w=(u[0]-ub[0])*n[0]+(u[1]-ub[1])*n[1]+(u[2]-ub[2])*n[2];
    if (w>0)
    {
        s.pux[i]=u[0]-w*n[0]; s.puy[i]=u[1]-w*n[1]; s.puz[i]=u[2]-w*n[2];
        auto& r=s.reception;
        if (r.bedMomentum)
        {
            const double m=packingMassAsDouble(s.pm[i]);
            for (int k=0;k<3;++k) atomicAdd(r.bedMomentum+3*size_t(receiver)+k,m*w*n[k]);
            atomicExch(r.bedActive,1);
        }
    }
    const double uo[3]={double(s.puxOld[i]),double(s.puyOld[i]),double(s.puzOld[i])};
    const double wo=(uo[0]-ub[0])*n[0]+(uo[1]-ub[1])*n[1]+(uo[2]-ub[2])*n[2];
    if (wo>0)
    {
        s.puxOld[i]=uo[0]-wo*n[0]; s.puyOld[i]=uo[1]-wo*n[1]; s.puzOld[i]=uo[2]-wo*n[2];
    }
}

__global__ void measurePackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    if (!s.reception.bedActive || !*s.reception.bedActive) return;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i]!=0) continue;
#endif
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        const double* p=s.reception.bedMomentum+3*size_t(c);
        if (p[0]==0 && p[1]==0 && p[2]==0) continue;
        atomicAdd(s.reception.bedMass+c,packingMassAsDouble(s.pm[i]));
    }
}

__global__ void applyPackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    if (!s.reception.bedActive || !*s.reception.bedActive) return;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i]!=0) continue;
#endif
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        const double M=s.reception.bedMass[c];
        if (!(M>0)) continue;
        const double* p=s.reception.bedMomentum+3*size_t(c);
        const double du[3]={p[0]/M,p[1]/M,p[2]/M};
        s.pux[i]+=du[0]; s.puy[i]+=du[1]; s.puz[i]+=du[2];
        s.puxOld[i]+=du[0]; s.puyOld[i]+=du[1]; s.puzOld[i]+=du[2];
    }
}

__global__ void clearPackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    if (!s.reception.bedActive || !*s.reception.bedActive) return;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c<s.nCells)
    {
        s.reception.bedMomentum[3*size_t(c)]=0;
        s.reception.bedMomentum[3*size_t(c)+1]=0;
        s.reception.bedMomentum[3*size_t(c)+2]=0;
        s.reception.bedMass[c]=0;
    }
}

__global__ void closePackingBedKernel(DeviceState* sp)
{
    if (!blockIdx.x && !threadIdx.x && sp->reception.bedActive) *sp->reception.bedActive=0;
}

inline cudaError_t settlePackingBed(DeviceState* s,cudaStream_t stream)
{
    if (!s->reception.bedActive || s->particleWorkGrid<=0) return cudaSuccess;
    const int block=s->particleBlockThreads, cellGrid=(s->nCells+block-1)/block;
    measurePackingBedKernel<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    applyPackingBedKernel<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    clearPackingBedKernel<<<cellGrid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    closePackingBedKernel<<<1,1,0,stream>>>(s->deviceState);
    return cudaGetLastError();
}

__device__ inline bool reservePackingInlet(DeviceState& s,int c,double mass)
{
    return !s.reception.mass || modifyPackingMass(s.reception.mass+c,mass,packingMassLimit(s,c));
}

__device__ inline void cancelPackingInlet(DeviceState& s,int c,double mass)
{
    if (s.reception.mass) modifyPackingMass(s.reception.mass+c,-mass,std::numeric_limits<double>::infinity());
}

#include "GpuPackingMassGrid.cuh"

template<bool Project>
__global__ void clearPackingReception(DeviceState* sp)
{
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c<s.nCells)
    {
        if (!Project || !s.reception.exactFlightMassReady) s.reception.mass[c]=0;
        s.reception.queue[1+s.nCells+c]=0;
        s.reception.arrivals[c]=0;
        if constexpr (!Project)
        {
            if (!c)
            {
                s.reception.freeFlightsReady=false;
                s.reception.exactFlightMassReady=false;
            }
        }
        if constexpr (Project)
        {
            s.reception.credit[c]=0;
            if (c==0)
            {
                s.reception.queue[0]=0;
                s.reception.crossings[0]=0;
                s.reception.bucket[0]=0;
            }
        }
    }
    if constexpr (Project)
    {
        const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
        // Projection only changes velocities. Its mass-grid certificate is
        // still valid when the actual receiving inventory is constructed.
        if (!s.reception.freeFlightsReady)
            measurePackingMassGrid(s.pm,s.pStatus,n,&s.reception.massGridLow,&s.reception.massGridHigh);
    }
}

__global__ void markPackingInlets(DeviceState* sp)
{
    auto& s=*sp;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<s.nBoundarySources)
    {
        const int c=s.sourceCell[j];
        if (c>=0 && c<s.nCells) atomicExch(s.reception.arrivals+c,1);
    }
}

// Native FP64 scatter avoids serial CAS retries at dense receivers. Each
// downward rounding loses less than one ulp of the final positive sum.
// Count only those additions and seal the upper bound before any decisions.
__device__ inline void addPackingInventory(DeviceState& s,int i,int c,bool exact,bool alreadyCounted)
{
    const double m=packingMassAsDouble(s.pm[i]);
    if (!(m>0) || !isfinite(m))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,39613,39,0,
            EntityKind::Particle,i,c,m));
        return;
    }
    // Unchanged flights still undergo the same physical-mass validation.
    if (alreadyCounted) return;
    if (exact) { addCertifiedPackingMass(s.reception.mass,c,s.pm[i],s.reception.massGridLow); return; }
    const double old=atomicAdd(s.reception.mass+c,m);
    if (__dadd_ru(old,m)!=__dadd_rn(old,m)) atomicAdd(s.reception.queue+1+s.nCells+c,1);
}

__device__ inline void admitPackingCrossing(ugkp::PackingReception& r,int i,int destination)
{
    r.next[i]=destination;
    const unsigned active=__activemask();
    const unsigned peers=__match_any_sync(active,destination);
    const int lane=threadIdx.x%warpSize, leader=__ffs(active)-1;
    if (lane==__ffs(peers)-1) atomicAdd(r.arrivals+destination,__popc(peers));
    int base=0;
    if (lane==leader) base=atomicAdd(r.crossings,__popc(active));
    base=__shfl_sync(active,base,leader);
    r.crossings[1+base+__popc(active&((1u<<lane)-1u))]=i;
}

template<bool Project>
__global__ void inventoryPackingFlights(DeviceState* sp,GPU_OPERATOR_TIME requestedDt)
{
    auto& s=*sp;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    const bool exact=Project && packingMassGridExact(s.reception.massGridLow,s.reception.massGridHigh,n);
    const auto dt=ugkwp::particleResidentStepDt(s,requestedDt);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        if constexpr (!Project)
            if (!s.reception.arrivals[c]) continue;
        int destination=c;
        bool alreadyCounted=false;
        if constexpr (Project)
        {
            const int cached=s.reception.freeFlightsReady
                ? s.reception.next[i] : ugkp::PackingReception::retrace;
            alreadyCounted=s.reception.exactFlightMassReady && cached!=ugkp::PackingReception::retrace;
            const int flight=cached==ugkp::PackingReception::retrace
                ? trackOneParticleLocalFaceWalk<false,true>(s,i,dt) : cached;
            const bool inside=flight==ugkp::PackingReception::insideDonor;
            destination=inside ? c : flight;
            s.reception.next[i]=inside ? ugkp::PackingReception::insideDonor : -1;
            if (destination<0) continue;
            if (destination!=c) admitPackingCrossing(s.reception,i,destination);
        }
        addPackingInventory(s,i,destination,exact,alreadyCounted);
    }
}

__device__ inline void reservePackingArrivals(DeviceState& s,int c)
{
    auto& r=s.reception;
    const int lane=threadIdx.x%warpSize;
    const int valid=min(warpSize,s.nCells-(c-lane));
    const unsigned mask=0xffffffffu>>(warpSize-valid);
    const int count=r.arrivals[c];
    int sum=count;
    for (int step=1;step<warpSize;step*=2)
    {
        const int other=__shfl_up_sync(mask,sum,step);
        if (lane>=step) sum+=other;
    }
    int base=0;
    if (lane==valid-1 && sum) base=atomicAdd(r.bucket,sum);
    base=__shfl_sync(mask,base,valid-1);
    const int end=count ? 1+base+sum : 0;
    r.arrivals[c]=end;
    r.bucketEnd[c]=end;
}

template<bool Project>
__global__ void sealPackingInventory(DeviceState* sp)
{
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    if constexpr (Project)
    {
        reservePackingArrivals(s,c);
        if (!c) { s.reception.massGridLow=2048; s.reception.massGridHigh=-2048; }
    }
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
    if (!s.reception.bucketEnd[c] || s.reception.mass[c]<=packingMassLimit(s,c)) return;
    s.reception.queue[1+s.nCells+c]=1;
    s.reception.queue[1+atomicAdd(s.reception.queue,1)]=c;
}

// All unconstrained flights are initially admitted, including counterflow
// between full cells. A veto returns the whole parcel to its original cell,
// which can in turn require another veto. Only queued receivers are visited;
// each flight can be revoked once, providing a finite bound without a cutoff.
constexpr int packingResolveThreads=1024;
constexpr int packingSelectBits=8;
constexpr int packingSelectBins=1<<packingSelectBits;

__global__ void bucketPackingArrivals(DeviceState* sp)
{
    auto& r=sp->reception;
    if (!r.queue[0]) return;
    const int count=r.crossings[0];
    for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.x)
    {
        const int i=r.crossings[1+k];
        const int destination=r.next[i];
        const unsigned peers=__match_any_sync(__activemask(),destination);
        const int lane=threadIdx.x%warpSize, leader=__ffs(peers)-1;
        int top=0;
        if (lane==leader) top=atomicSub(r.arrivals+destination,__popc(peers));
        top=__shfl_sync(peers,top,leader);
        r.bucket[top-1-__popc(peers&((1u<<lane)-1u))]=i;
    }
}

template<bool Up=false,class Real>
__device__ inline unsigned long long packingMassUnits(Real mass,int scale)
{
    unsigned long long significand;
    int unit;
    if constexpr (sizeof(Real)==sizeof(float))
    {
        const unsigned bits=__float_as_uint(mass);
        const int e=int(bits>>23);
        significand=(bits&0x7fffffu)|(e ? 0x800000u : 0u);
        unit=e ? e-150 : -149;
    }
    else
    {
        const auto bits=static_cast<unsigned long long>(__double_as_longlong(mass));
        const int e=int(bits>>52);
        significand=(bits&0xfffffffffffffULL)|(e ? 0x10000000000000ULL : 0ULL);
        unit=e ? e-1075 : -1074;
    }
    const int shift=unit-scale;
    if (shift>=0) return significand<<shift;
    const unsigned long long units=shift>-64 ? significand>>-shift : 0ULL;
    if constexpr (Up)
        return units+((shift>-64 ? significand&((1ULL<<-shift)-1ULL) : significand)!=0ULL);
    return units;
}

__device__ inline bool packingReceiverFits(double mass,unsigned long long units,double unit,double limit)
{
    return __dsub_ru(mass,__dmul_rd(__ull2double_rd(units),unit))<=limit;
}

__device__ inline void addPackingSelectBin(unsigned long long* bins,int bin,unsigned long long units)
{
    const unsigned peers=__match_any_sync(__activemask(),bin);
    const unsigned low=__reduce_add_sync(peers,unsigned(units&0x1fffffu));
    const unsigned middle=__reduce_add_sync(peers,unsigned((units>>21)&0x1fffffu));
    const unsigned high=__reduce_add_sync(peers,unsigned(units>>42));
    if (int(threadIdx.x%warpSize)==__ffs(peers)-1)
        atomicAdd(bins+bin,(static_cast<unsigned long long>(high)<<42)
            +(static_cast<unsigned long long>(middle)<<21)+low);
}

__device__ inline void creditPackingDonor(DeviceState& s,int donor,double credit,int* pending,int* onQueue,int& count)
{
    double received;
    if (modifyPackingMass(s.reception.mass+donor,credit,std::numeric_limits<double>::infinity(),&received)
        && received>packingMassLimit(s,donor) && !atomicExch(onQueue+donor,1))
        pending[atomicAdd(&count,1)]=donor;
}

// All unconstrained flights are initially admitted, including counterflow
// between full cells. A veto returns the whole parcel to its original cell,
// which can in turn require another veto. Only queued receivers are visited;
// each flight can be revoked once, providing a finite bound without a cutoff.
__global__ void __launch_bounds__(packingResolveThreads) resolvePackingReceivers(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    if (threadIdx.x==0)
    {
        r.freeFlightsReady=false;
        r.exactFlightMassReady=false;
    }
    if (!r.queue[0]) return;

    int* pending=r.queue+1;
    int* onQueue=pending+s.nCells;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    const int top=((n>1 ? 31-__clz(unsigned(n-1)) : 0)/packingSelectBits)*packingSelectBits;
    const int lane=threadIdx.x%warpSize;
    __shared__ unsigned long long bins[packingSelectBins], warpSums[packingSelectBins/32], above, chosen;
    __shared__ int count, receiver, threshold;
    __shared__ double held;
    if (threadIdx.x==0) count=r.queue[0];
    for (;;)
    {
        if (threadIdx.x==0)
        {
            receiver=count ? pending[--count] : -1;
            if (receiver>=0)
            {
                onQueue[receiver]=0;
                held=__longlong_as_double(
                    atomicCAS(reinterpret_cast<unsigned long long*>(r.mass+receiver),0ULL,0ULL));
            }
            above=0;
            threshold=0;
        }
        __syncthreads();
        const int c=receiver;
        if (c<0) return;
        const int begin=r.arrivals[c], end=r.bucketEnd[c];
        const double mass=held, limit=packingMassLimit(s,c);
        if (!(mass>limit) || begin==end)
        {
            __syncthreads();
            continue;
        }
        const int scale=ilogb(mass)-61;
        const double unit=ldexp(1.0,scale);
        for (int shift=top;;shift-=packingSelectBits)
        {
            for (int b=threadIdx.x;b<packingSelectBins;b+=blockDim.x) bins[b]=0;
            __syncthreads();
            const unsigned long long range=static_cast<unsigned long long>(threshold)>>(shift+packingSelectBits);
            for (int k=begin+threadIdx.x;k<end;k+=blockDim.x)
            {
                const int i=r.bucket[k];
                if (r.next[i]==ugkp::PackingReception::denied
                    || static_cast<unsigned long long>(i)>>(shift+packingSelectBits)!=range) continue;
                addPackingSelectBin(bins,(i>>shift)&(packingSelectBins-1),packingMassUnits(s.pm[i],scale));
            }
            __syncthreads();
            unsigned long long suffix=0;
            if (threadIdx.x<packingSelectBins)
            {
                suffix=bins[threadIdx.x];
                for (int step=1;step<warpSize;step*=2)
                {
                    const unsigned long long other=__shfl_down_sync(0xffffffffu,suffix,step);
                    if (lane+step<warpSize) suffix+=other;
                }
                if (!lane) warpSums[threadIdx.x/warpSize]=suffix;
            }
            __syncthreads();
            bool fits=false;
            if (threadIdx.x<packingSelectBins)
            {
                for (int w=threadIdx.x/warpSize+1;w<packingSelectBins/warpSize;++w) suffix+=warpSums[w];
                fits=packingReceiverFits(mass,above+suffix,unit,limit);
            }
            const int accepted=__syncthreads_count(fits);
            if (threadIdx.x==max(accepted,1)-1)
            {
                chosen=above+suffix;
                if (accepted)
                {
                    threshold|=(accepted-1)<<shift;
                    above+=suffix-bins[threadIdx.x];
                }
            }
            __syncthreads();
            if (!accepted || !shift) break;
        }
        const int cut=threshold;
        for (int k=begin+threadIdx.x;k<end;k+=blockDim.x)
        {
            const int i=r.bucket[k];
            if (i<cut || r.next[i]==ugkp::PackingReception::denied) continue;
            r.next[i]=ugkp::PackingReception::denied;
            atomicAdd(r.credit+s.pCellId[i],packingMassUnits<true>(s.pm[i],scale));
        }
        __syncthreads();
        for (int k=begin+threadIdx.x;k<end;k+=blockDim.x)
        {
            const int i=r.bucket[k];
            if (i<cut) continue;
            const int donor=s.pCellId[i];
            const unsigned long long units=atomicExch(r.credit+donor,0ULL);
            if (units)
                creditPackingDonor(s,donor,__dmul_ru(__ull2double_ru(units),unit),pending,onQueue,count);
        }
        if (threadIdx.x==0)
            modifyPackingMass(r.mass+c,-__dmul_rd(__ull2double_rd(chosen),unit),
                std::numeric_limits<double>::infinity());
        __syncthreads();
    }
}

template<bool Project>
inline cudaError_t preparePackingReception(DeviceState* s,GPU_OPERATOR_TIME dt,cudaStream_t stream)
{
    if (!s->reception.mass || s->particleWorkGrid<=0) return cudaSuccess;
    const int block=s->particleBlockThreads, grid=(s->nCells+block-1)/block;
    const int clearGrid=Project && s->particleWorkGrid>grid ? s->particleWorkGrid : grid;
    clearPackingReception<Project><<<clearGrid,block,0,stream>>>(s->deviceState);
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
        bucketPackingArrivals<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
        resolvePackingReceivers<<<1,packingResolveThreads,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
    }
    return e;
}

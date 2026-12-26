#pragma once
#include "GpuParticleCellReduction.cuh"
#include "ParticleResidentInterval.H"
#include "ParticleBaseSlot.H"
#include "GpuPackingMassGrid.cuh"

template<bool Preview>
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

__device__ inline bool tryPackingTransit(DeviceState& s,int i,int donor,int next)
{
    if (s.reception.crossings[1+i]==next) return false;
    const double m=packingMassAsDouble(s.pm[i]);
    if (!modifyPackingMass(s.reception.mass+next,m,packingMassLimit(s,next))) return false;
    modifyPackingMass(s.reception.mass+donor,-m,std::numeric_limits<double>::infinity());
    return true;
}

#include "GpuPackingBedLaunch.cuh"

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
                s.reception.largestReceiver=0;
                s.reception.queue[0]=0;
                if constexpr (splitPackingFlightPreview)
                {
                    auto& r=s.reception;
                    r.pendingTracking=r.exactFlightMassReady && !r.flightInventoryRequired
                        && !r.deferInteriorFlight ? r.crossings[0] : -1;
                }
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
            measurePackingMassGrid(s,n);
    }
}

__global__ void markPackingInlets(DeviceState* sp)
{
    auto& s=*sp;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<s.nBoundarySources)
    {
        const int c=s.sourceCell[j];
        if (c>=0 && c<s.nCells) atomicExch(s.reception.arrivals+c,j+1);
    }
}

// Native FP64 scatter avoids serial CAS retries at dense receivers. Each
// downward rounding loses less than one ulp of the final positive sum.
// Count only those additions and seal the upper bound before any decisions.
__device__ __forceinline__ void addPackingUpperBound(DeviceState& s,int c,double sum)
{
    const double old=atomicAdd(s.reception.mass+c,sum);
    if (__dadd_ru(old,sum)!=__dadd_rn(old,sum)) atomicAdd(s.reception.queue+1+s.nCells+c,1);
}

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
    const double sum=groupedPackingMass(c,s.pm[i]);
    if (!(sum>0)) return;
    addPackingUpperBound(s,c,sum);
}

__device__ inline void admitPackingCrossing(ugkp::PackingReception& r,int i,int destination)
{
    r.next[i]=destination;
    const unsigned active=__activemask();
    const unsigned peers=__match_any_sync(active,destination);
    if (int(threadIdx.x%warpSize)==__ffs(peers)-1) atomicAdd(r.arrivals+destination,__popc(peers));
    appendPackingFlight(r.crossings,i);
}

__device__ __forceinline__ void inventoryPackingInletCells(DeviceState& s)
{
    const unsigned sources=s.nBoundarySources;
    const unsigned first=blockIdx.x%sources;
    const unsigned stripe=blockIdx.x/sources;
    const unsigned blocks=gridDim.x/sources+unsigned(first<gridDim.x%sources);
    for (unsigned j=first;j<sources;j+=gridDim.x)
    {
        const int c=s.sourceCell[j];
        if (c<0 || c>=s.nCells || s.reception.arrivals[c]!=int(j+1)) continue;
        const unsigned begin=s.preBaseCellOffset[c],end=s.preBaseCellOffset[c+1];
        const unsigned offset=begin+stripe*blockDim.x+threadIdx.x;
        if (offset>=end) continue;
        double sum=0.;
        for (unsigned pos=offset;pos<end;pos+=blocks*blockDim.x)
        {
            const int i=ugkp::particleBaseSlot(s,int(pos));
            const double m=packingMassAsDouble(s.pm[i]);
            if (!(m>0) || !isfinite(m))
            {
                addPackingInventory(s,i,c,false,false);
                continue;
            }
            sum=__dadd_ru(sum,m);
        }
        const unsigned active=__activemask();
        const int lane=threadIdx.x%warpSize, first=__ffs(active)-1;
        if (((active>>first)&((active>>first)+1u))==0)
        {
            const int size=__popc(active);
            for (int step=1;step<size;step*=2)
            {
                const double other=__shfl_down_sync(active,sum,step);
                if (lane-first+step<size) sum=__dadd_ru(sum,other);
            }
            if (lane!=first) continue;
        }
        if (sum>0) addPackingUpperBound(s,c,sum);
    }
}

template<bool Project>
__global__ void inventoryPackingFlights(DeviceState* sp,GPU_OPERATOR_TIME requestedDt)
{
    auto& s=*sp;
    if constexpr (Project)
        if (s.reception.exactFlightMassReady && !s.reception.flightInventoryRequired) return;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    if constexpr (!Project)
    {
        if (s.csrCellLocalPathEnabled && s.preBaseDirectoryReady && *s.preBaseParticleCountDevice==n)
        {
            inventoryPackingInletCells(s);
            return;
        }
    }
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
                ? trackOneParticleLocalFaceWalk<true>(s,i,dt) : cached;
            const bool inside=flight==ugkp::PackingReception::insideDonor;
            destination=inside ? c : flight;
            if (cached!=ugkp::PackingReception::insideDonor)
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
    int arriving=0;
    if constexpr (Project)
    {
        arriving=s.reception.arrivals[c];
        reservePackingArrivals(s,c);
        if (!c)
        {
            auto& r=s.reception;
            r.massGridLow=2048;
            r.massGridHigh=-2048;
            if (s.csrCellLocalPathEnabled && !r.massPatternChecked)
            {
                r.injectionMassOnly=!r.massMismatch && s.injectionParcelMass>=std::numeric_limits<GPU_OPERATOR_REAL>::min()
                    && isfinite(s.injectionParcelMass);
                r.massPatternChecked=true;
            }
        }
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
    atomicMax(&s.reception.largestReceiver,arriving);
    s.reception.queue[1+s.nCells+c]=1;
    s.reception.queue[1+atomicAdd(s.reception.queue,1)]=c;
}

// All unconstrained flights are initially admitted, including counterflow
// between full cells. A veto returns the whole parcel to its original cell,
// which can in turn require another veto. Only queued receivers are visited;
// each flight can be revoked once, providing a finite bound without a cutoff.
constexpr int packingSelectBits=ugkp::PackingReception::selectBits;
constexpr int packingSelectBins=1<<packingSelectBits;
constexpr int packingPriorityBits=32;

__device__ __forceinline__ unsigned long long packingPriorityEpoch(const DeviceState& s)
{
    const double end=ugkwp::particleResidentEndTime(s,0.0);
    return mixSeed(s.rngSeed^0x6a09e667f3bcc909ULL^static_cast<unsigned long long>(__double_as_longlong(end)))
        ^mixSeed(s.particleResidentInterval.packingSalt+0xbb67ae8584caa73bULL);
}

__device__ __forceinline__ unsigned long long packingArrivalPriority(const DeviceState& s,int i,unsigned long long epoch)
{
    return mixSeed(s.pOrigId[i]^epoch)>>(64-packingPriorityBits);
}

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned peers=__match_any_sync(__activemask(),bin);
    const unsigned low=__reduce_add_sync(peers,unsigned(units&0x1fffffu));
    const unsigned middle=__reduce_add_sync(peers,unsigned((units>>21)&0x1fffffu));
    const unsigned high=__reduce_add_sync(peers,unsigned(units>>42));
    if (int(threadIdx.x%warpSize)==__ffs(peers)-1)
        atomicAdd(bins+bin,(static_cast<unsigned long long>(high)<<42)
            +(static_cast<unsigned long long>(middle)<<21)+low);
#else
    atomicAdd(bins+bin,units);
#endif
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
__global__ void resolvePackingReceivers(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if (!tid)
    {
        r.freeFlightsReady=false;
        r.exactFlightMassReady=false;
    }
    if (!r.queue[0]) return;
    const int singleLimit=2*int(blockDim.x);
    const PackingWave team{gridDim.x>1 && r.largestReceiver>singleLimit};
    if (!team.wide && blockIdx.x) return;
    int* pending=r.queue+1;
    int* onQueue=pending+s.nCells;
    constexpr int top=packingPriorityBits-packingSelectBits;
    static_assert(packingPriorityBits<=32);
    const unsigned long long epoch=packingPriorityEpoch(s);
    const int lane=threadIdx.x%warpSize;
    __shared__ unsigned long long warpSums[packingSelectBins/32],local[packingSelectBins];
    __shared__ ugkp::PackingSelection single;
    __shared__ unsigned int lowestKey[packingSelectBins],highestKey[packingSelectBins];
    auto& requests=team.wide ? r.selection : single;
    if (!tid) requests.count=r.queue[0];
    if (team.wide && tid<packingSelectBins && tid>=s.nCells) r.credit[tid]=0;
    for (;;)
    {
        if (!tid)
        {
            requests.receiver=requests.count ? pending[--requests.count] : -1;
            if (requests.receiver>=0)
            {
                onQueue[requests.receiver]=0;
                requests.held=__longlong_as_double(atomicCAS(reinterpret_cast<unsigned long long*>(r.mass+requests.receiver),0ULL,0ULL));
            }
            requests.above=0;
            requests.threshold=0;
            if (team.wide)
            {
                single.threshold=0;
                single.above=0;
            }
        }
        team.sync();
        const int c=requests.receiver;
        if (c<0) return;
        const int begin=r.arrivals[c],end=r.bucketEnd[c];
        const double mass=requests.held,limit=packingMassLimit(s,c);
        if (!(mass>limit) || begin==end)
        {
            team.sync();
            continue;
        }
        const PackingWave wave{team.wide && end-begin>singleLimit};
        if (wave.wide || !blockIdx.x)
        {
            const int stride=wave.wide ? int(gridDim.x*blockDim.x) : int(blockDim.x);
            auto& q=wave.wide ? requests : single;
            auto* bins=wave.wide ? r.credit : local;
            const int scale=ilogb(mass)-61;
            const double unit=ldexp(1.0,scale);
            for (int shift=top;;shift-=packingSelectBits)
            {
                if (!wave.wide)
                {
                    bins[tid]=0;
                    lowestKey[tid]=0xffffffffu;
                    highestKey[tid]=0;
                    __syncthreads();
                }
                const auto range=q.threshold>>(shift+packingSelectBits);
                for (long long k=begin+static_cast<long long>(tid);k<end;k+=stride)
                {
                    const int i=r.bucket[k];
                    if (r.next[i]==ugkp::PackingReception::denied) continue;
                    const auto key=packingArrivalPriority(s,i,epoch);
                    if (key>>(shift+packingSelectBits)!=range) continue;
                    const int bin=int(key>>shift)&(packingSelectBins-1);
                    addPackingSelectBin(bins,bin,packingMassUnits(s.pm[i],scale));
                    if (!wave.wide && shift)
                    {
                        atomicMin(lowestKey+bin,static_cast<unsigned>(key));
                        atomicMax(highestKey+bin,static_cast<unsigned>(key));
                    }
                }
                wave.sync();
                if (!blockIdx.x)
                {
                    unsigned long long item=0,suffix=0;
                    if (tid<packingSelectBins)
                    {
                        item=suffix=bins[tid];
                        if (wave.wide) bins[tid]=0;
                        for (int step=1;step<warpSize;step*=2)
                        {
                            const unsigned long long other=__shfl_down_sync(0xffffffffu,suffix,step);
                            if (lane+step<warpSize) suffix+=other;
                        }
                        if (!lane) warpSums[tid/warpSize]=suffix;
                    }
                    __syncthreads();
                    bool fits=false;
                    if (tid<packingSelectBins)
                    {
                        for (int w=tid/warpSize+1;w<packingSelectBins/warpSize;++w) suffix+=warpSums[w];
                        fits=packingReceiverFits(mass,q.above+suffix,unit,limit);
                    }
                    const int accepted=__syncthreads_count(fits);
                    if (tid==max(accepted,1)-1)
                    {
                        q.chosen=q.above+suffix;
                        q.done=!accepted;
                        if (accepted)
                        {
                            q.threshold|=static_cast<unsigned long long>(accepted-1)<<shift;
                            q.above+=suffix-item;
                            if (!wave.wide && shift)
                            {
                                const unsigned lower=lowestKey[tid],upper=highestKey[tid];
                                if (lower==upper)
                                {
                                    q.threshold=upper;
                                    q.done=true;
                                }
                            }
                        }
                    }
                }
                wave.sync();
                if (q.done || !shift) break;
            }
            const unsigned long long cut=q.threshold;
            for (long long k=begin+static_cast<long long>(tid);k<end;k+=stride)
            {
                const int i=r.bucket[k];
                if (r.next[i]==ugkp::PackingReception::denied || packingArrivalPriority(s,i,epoch)<cut) continue;
                r.crossings[1+i]=c;
                r.next[i]=ugkp::PackingReception::denied;
                addPackingSelectBin(r.credit,s.pCellId[i],packingMassUnits<true>(s.pm[i],scale));
            }
            wave.sync();
            for (long long k=begin+static_cast<long long>(tid);k<end;k+=stride)
            {
                const int i=r.bucket[k];
                if (packingArrivalPriority(s,i,epoch)<cut) continue;
                const int donor=s.pCellId[i];
                if (!particleGroupLeader(donor)) continue;
                const unsigned long long units=atomicExch(r.credit+donor,0ULL);
                if (units)
                    creditPackingDonor(s,donor,__dmul_ru(__ull2double_ru(units),unit),pending,onQueue,requests.count);
            }
            if (!tid)
                modifyPackingMass(r.mass+c,-__dmul_rd(__ull2double_rd(q.chosen),unit),
                    std::numeric_limits<double>::infinity());
        }
        team.sync();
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
        void* args[]={&s->deviceState};
        e=cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(resolvePackingReceivers),
            dim3(s->reception.resolveGrid),dim3(packingSelectBins),args,0,stream);
    }
    return e;
}

#pragma once

constexpr bool splitPackingFlightPreview = sizeof(GPU_OPERATOR_REAL)==sizeof(float);

// A positive finite mass is an integer multiple of 2^low, with highest
// nonzero bit high. Compare the raw formats so subnormals keep their units.
template<class Real>
__device__ inline void packingMassBitRange(Real mass,int& low,int& high)
{
    int unit,first,last;
    if constexpr (sizeof(Real)==sizeof(float))
    {
        const unsigned bits=__float_as_uint(mass);
        if (!bits || bits>=0x7f800000u) { low=-2048; high=2048; return; }
        const int e=int(bits>>23);
        const unsigned significand=(bits&0x7fffffu)|(e ? 0x800000u : 0u);
        unit=e ? e-127-23 : -149;
        first=__ffs(significand)-1;
        last=e ? 23 : 31-__clz(significand);
    }
    else
    {
        const auto bits=static_cast<unsigned long long>(__double_as_longlong(mass));
        if (!bits || bits>=0x7ff0000000000000ULL) { low=-2048; high=2048; return; }
        const int e=int(bits>>52);
        const auto significand=(bits&0xfffffffffffffULL)|(e ? 0x10000000000000ULL : 0ULL);
        unit=e ? e-1023-52 : -1074;
        first=__ffsll(significand)-1;
        last=e ? 52 : 63-__clzll(significand);
    }
    low=min(low,unit+first);
    high=max(high,unit+last);
}

__device__ __forceinline__ int reservePackingWarpSlot(int* count,unsigned active)
{
    const unsigned lane=threadIdx.x%warpSize;
    const int leader=__ffs(active)-1;
    int start=0;
    if (int(lane)==leader) start=atomicAdd(count,__popc(active));
    start=__shfl_sync(active,start,leader);
    return start+__popc(active&((1u<<lane)-1));
}

__device__ __forceinline__ void appendPackingFlight(int* list,int i)
{
    list[1+reservePackingWarpSlot(list,__activemask())]=i;
}

template<class State>
__device__ inline double packingMassLimit(const State& s,int c)
{
    return __dmul_rd(__dmul_rd(double(s.rhoSolid),double(s.packingFraction)),double(s.V[c]));
}

template<class State>
__device__ inline void measurePackingMassGrid(State& s,int n)
{
    auto& r=s.reception;
    int low=2048,high=-2048;
    if (r.injectionMassOnly && s.csrCellLocalPathEnabled)
    {
        if (!blockIdx.x && !threadIdx.x && n>0)
        {
            packingMassBitRange(s.injectionParcelMass,low,high);
            r.massGridLow=low;
            r.massGridHigh=high;
        }
        return;
    }
    const bool check=s.csrCellLocalPathEnabled && !r.massPatternChecked;
    bool mismatch=false;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]==1)
        {
            const auto m=s.pm[i];
            packingMassBitRange(m,low,high);
            if (check && m!=s.injectionParcelMass) mismatch=true;
        }
        else if (check) mismatch=true;
    }
    if (check && __syncthreads_or(mismatch) && !threadIdx.x) atomicExch(&r.massMismatch,1);
    int* gridLow=&r.massGridLow;
    int* gridHigh=&r.massGridHigh;
    const int lane=threadIdx.x%warpSize;
    const int valid=min(warpSize,int(blockDim.x)-int(threadIdx.x)+lane);
    const unsigned mask=0xffffffffu>>(warpSize-valid);
#if __CUDA_ARCH__ >= 800
    low=__reduce_min_sync(mask,low);
    high=__reduce_max_sync(mask,high);
#else
    for (int step=warpSize/2;step;step/=2)
    {
        const int otherLow=__shfl_down_sync(mask,low,step);
        const int otherHigh=__shfl_down_sync(mask,high,step);
        if (lane+step<valid) { low=min(low,otherLow); high=max(high,otherHigh); }
    }
#endif
    __shared__ int lows[32],highs[32];
    if (!lane) { lows[threadIdx.x/warpSize]=low; highs[threadIdx.x/warpSize]=high; }
    __syncthreads();
    if (!threadIdx.x)
    {
        const int warps=(blockDim.x+warpSize-1)/warpSize;
        for (int i=1;i<warps;++i) { low=min(low,lows[i]); high=max(high,highs[i]); }
        if (low!=2048) { atomicMin(gridLow,low); atomicMax(gridHigh,high); }
    }
}

template<class Real = double>
__device__ inline bool packingMassGridExact(int low,int high,int n)
{
    if (low>high || n<1) return false;
    const int countBits=n>1 ? 32-__clz(unsigned(n-1)) : 0;
    // Each mass is < 2^(high+1). Any subset on this grid needs at most
    // high+1+ceil(log2(n))-low significand bits, including intermediate sums.
    const int digits = sizeof(Real)==sizeof(float) ? 24 : 53;
    const int maxExponent = sizeof(Real)==sizeof(float) ? 127 : 1023;
    return high+1+countBits-low<=digits && high+countBits<=maxExponent;
}

// CUDA global atom.add.f32 flushes subnormal operands and results. A
// nonnegative mass grid with low >= -126 cannot produce a subnormal sum.
__device__ inline float packingMassAddRn(float a,float b)
{
    float out;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
    return out;
}
__device__ inline double packingMassAddRn(double a,double b) { return __dadd_rn(a,b); }

__device__ inline double packingMassAsDouble(float x)
{
    double out;
    asm("cvt.f64.f32 %0, %1;" : "=d"(out) : "f"(x));
    return out;
}
__device__ inline double packingMassAsDouble(double x) { return x; }

template<class Sum>
__device__ inline void addPackingMass(Sum* field,Sum mass,int low)
{
    if constexpr (sizeof(Sum)==sizeof(float))
    {
        if (low < -126)
        {
            auto* bits=reinterpret_cast<unsigned*>(field);
            unsigned old=atomicCAS(bits,0u,0u);
            for (;;)
            {
                const unsigned next=__float_as_uint(packingMassAddRn(__uint_as_float(old),mass));
                const unsigned seen=atomicCAS(bits,old,next);
                if (seen==old) return;
                old=seen;
            }
        }
    }
    atomicAdd(field,mass);
}

template<class Real>
__device__ __forceinline__ double groupedPackingMass(int cell,Real mass)
{
#if __CUDA_ARCH__ >= 700
    if constexpr (sizeof(Real)==sizeof(float))
    {
        const unsigned active=__activemask();
        const unsigned peers=__match_any_sync(active,cell)&__match_any_sync(active,__float_as_uint(mass));
        if (int(threadIdx.x%warpSize)!=__ffs(peers)-1) return 0.;
        return packingMassAsDouble(mass)*double(__popc(peers));
    }
#endif
    return packingMassAsDouble(mass);
}

template<class Real>
__device__ inline void addPackingMassGroup(double* field,int cell,Real mass)
{
    const double m=groupedPackingMass(cell,mass);
    if (m>0) atomicAdd(field,m);
}

// Remove a changed flight before admission counts its new destination. All
// removals finish before any additions, so intermediate sums stay subsets of
// the certified inventory, including for counterflow between full cells.
template<class State,class Remove>
__device__ inline void invalidatePackingPrediction(State& s,int particle,int donor,Remove remove)
{
    auto& r=s.reception;
    if (!r.next) return;
    if (r.exactFlightMassReady)
    {
        const int flight=r.next[particle];
        const int previous=flight==r.insideDonor ? donor : flight;
        if (previous>=0)
        {
            const double mass=packingMassAsDouble(s.pm[particle]);
            if (mass>0 && isfinite(mass)) remove(previous,-mass);
        }
    }
    r.next[particle]=r.retrace;
}
template<class State>
__device__ inline void invalidatePackingPrediction(State& s,int particle,int donor)
{
    invalidatePackingPrediction(s,particle,donor,[&](int c,double m) { atomicAdd(s.reception.mass+c,m); });
}

// Invoke only when every partial sum is representable in Sum.
template<class Sum, class Real>
__device__ inline void addCertifiedPackingMass(Sum* field, int cell, Real parcelMass, int low)
{
    if constexpr (sizeof(Sum)>sizeof(Real))
    {
        addPackingMassGroup(field+cell,cell,parcelMass);
        return;
    }
    Sum mass=parcelMass;
#if __CUDA_ARCH__ >= 700
    const unsigned peers=__match_any_sync(__activemask(),cell);
    const int first=__ffs(peers)-1;
    const unsigned span=peers>>first;
    if ((span & (span+1u))==0)
    {
        const int rank=int(threadIdx.x%warpSize)-first, size=__popc(peers);
        for (int offset=1;offset<size;offset*=2)
        {
            const Sum other=__shfl_down_sync(peers,mass,offset);
            if (rank+offset<size) mass=packingMassAddRn(mass,other);
        }
        if (rank!=0) return;
    }
#endif
    addPackingMass(field+cell,mass,low);
}

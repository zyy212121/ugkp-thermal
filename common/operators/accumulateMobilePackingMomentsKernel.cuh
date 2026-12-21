#pragma once
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"
#include "GpuPackingPreviewPlanes.cuh"
#include "wall/ParticleSpreadEligibility.H"

template<class State>
__device__ __forceinline__ bool packingPreviewInside(const State& s,int c,double x,double y,double z)
{
    using Plane=ugkp::packingPreview::Plane;
    const auto* boxes=s.reception.donorBounds;
    if (!boxes) return pointInsideCell(s,c,x,y,z);
    const auto* data=ugkp::packingPreview::records(boxes,s.nCells);
    const int start=s.cellPlaneStart[c], count=s.cellPlaneCount[c];
    const Plane box=data[0];
    if (!(fabs(x)<=box.x && fabs(y)<=box.y && fabs(z)<=box.z)) return false;
    const float u=__double2float_rn(x), v=__double2float_rn(y), w=__double2float_rn(z);
    for (int j=0; j<count; ++j)
    {
        const Plane q=data[1+size_t(start)+j];
        if (!(q.x*u + q.y*v + q.z*w <= q.w)) return false;
    }
    return count>0;
}

template<bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&, int, GPU_OPERATOR_TIME);

__device__ __forceinline__ GPU_OPERATOR_REAL mobilePackingParcelMass(const DeviceState& s, int i)
{
    const GPU_OPERATOR_REAL raw = ugkp::particleMass(s,i);
    if constexpr (sizeof(GPU_OPERATOR_REAL) == sizeof(float))
        return __float_as_uint(raw) < 0x7f800000u ? raw : GPU_OPERATOR_R(0);
    else
        return clampMin(finiteOr(raw, GPU_OPERATOR_R(0)), GPU_OPERATOR_R(0));
}

__device__ __forceinline__ bool compactPackingFlights
(
    const DeviceState& s, bool exact, GPU_OPERATOR_TIME dt
)
{
    return exact && s.reception.crossings && dt > 0 && s.maxFaceWalkHops > 0;
}

__device__ __forceinline__ void accumulatePackingFlight
(
    DeviceState& s, int i, int c, GPU_OPERATOR_TIME dt,
    GPU_OPERATOR_REAL m, int low, bool exact
)
{
    const int flight = trackOneParticleLocalFaceWalk<true>(s, i, dt);
    if (s.reception.next) s.reception.next[i] = flight;
    const int destination = flight == ugkp::PackingReception::insideDonor ? c : flight;
    if (destination < 0) return;
    if (exact) addCertifiedPackingMass(s.reception.mass, destination, m, low);
    else addPackingMass(s.mobilePackingPredictedMass + destination, m, low);
}

__device__ __forceinline__ double interiorDisplacement(GPU_OPERATOR_REAL sum, GPU_OPERATOR_TIME dt)
{
    return __dmul_rn(0.5*double(sum),dt);
}

__device__ __forceinline__ bool reversibleFlight(double from,double to,double delta)
{
    return __double_as_longlong(__dsub_rn(to,delta))==__double_as_longlong(from);
}

struct PackingMomentPass
{
    int low;
    bool exact,exactNative,compact;
    int* mobileCountsForUnsortedDirectory;

    __device__ __forceinline__ PackingMomentPass(const DeviceState& s,int n,GPU_OPERATOR_TIME dt)
        :low(s.reception.massGridLow),
         exact(packingMassGridExact(low,s.reception.massGridHigh,n)),
         exactNative(packingMassGridExact<GPU_OPERATOR_REAL>(low,s.reception.massGridHigh,n)),
         compact(compactPackingFlights(s,exact,dt)),
         mobileCountsForUnsortedDirectory(s.csrCellLocalPathEnabled ? nullptr : s.packingCellCount)
    {}

    __device__ __forceinline__ void add(DeviceState& s,int i,GPU_OPERATOR_TIME dt,
        const ParticleFlightVector* local=nullptr,const double3* from=nullptr) const
    {
        if (s.pStatus[i] != 1)
        {
            if (splitPackingFlightPreview && compact && s.pStatus[i] && !s.reception.deferInteriorFlight)
                appendPackingFlight(s.reception.crossings,~i);
            return;
        }
        const int c = s.pCellId[i];
        if (c < 0 || c >= s.nCells)
        {
            return;
        }
        const GPU_OPERATOR_REAL m = mobilePackingParcelMass(s, i);
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i] != 0)
        {
            if (s.reception.next) s.reception.next[i]=c;
            if (exact) addCertifiedPackingMass(s.reception.mass,c,m,low);
            if (exactNative) addCertifiedPackingMass(s.packingStuckRho,c,m,low);
            else if (exact && low>=-126) addPackingMassGroup(&s.reception.bed[c].fixed,c,m);
            else addPackingMass(s.packingStuckRho+c,m,low);
            return;
        }
#endif
        if (exactNative) addCertifiedPackingMass(s.mobilePackingRho,c,m,low);
        else if (exact && low>=-126) addPackingMassGroup(&s.reception.bed[c].mobile,c,m);
        else addPackingMass(s.mobilePackingRho+c,m,low);
        if (mobileCountsForUnsortedDirectory) atomicAdd(&mobileCountsForUnsortedDirectory[c], 1);
        if constexpr (!splitPackingFlightPreview)
        {
            accumulatePackingFlight(s, i, c, dt, m, low, exact);
            return;
        }
        if (!compact) return;
        const auto sum=local ? *local : particleFlightSum(s,i);
        const auto dx = interiorDisplacement(sum.x,dt);
        const auto dy = interiorDisplacement(sum.y,dt);
        const auto dz = interiorDisplacement(sum.z,dt);
        const double x=from ? from->x : __ldcs(s.px+i);
        const double y=from ? from->y : __ldcs(s.py+i);
        const double z=from ? from->z : __ldcs(s.pz+i);
        const double x1=x+0.5*sum.x*dt;
        const double y1=y+0.5*sum.y*dt;
        const double z1=z+0.5*sum.z*dt;
        if (packingPreviewInside(s, c, x1, y1, z1))
        {
            if (s.reception.next)
            {
                int flag=ugkp::PackingReception::insideDonor;
#if GPU_OPERATOR_THERMAL
                const bool canAdvance = s.particleWallHeatTransferEnabled
                    || s.pStuckFaceId[i]>=ugkp::spreadEligibleFace;
#else
                constexpr bool canAdvance=true;
#endif
                if (!s.reception.deferInteriorFlight && canAdvance
                    && (reversibleFlight(x,x1,dx) & reversibleFlight(y,y1,dy) & reversibleFlight(z,z1,dz)))
                {
                    __stcs(s.px+i,x1);
                    __stcs(s.py+i,y1);
                    __stcs(s.pz+i,z1);
                    flag=ugkp::PackingReception::advancedInside;
                }
                if (flag==ugkp::PackingReception::insideDonor && !s.reception.deferInteriorFlight)
                    appendPackingFlight(s.reception.crossings,~i);
                s.reception.next[i]=flag;
            }
            addCertifiedPackingMass(s.reception.mass, c, m, low);
        }
        else
        {
            appendPackingFlight(s.reception.crossings,i);
        }
    }
};

__global__ void accumulateMobilePackingMomentsKernel(DeviceState* sp,GPU_OPERATOR_TIME requestedDt)
{
    DeviceState& s=*sp;
    const auto dt=ugkwp::particleResidentStepDt(s,requestedDt);
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    const PackingMomentPass pass(s,n,dt);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        pass.add(s,i,dt);
}

__global__ void resolveMobilePackingFlights(DeviceState* sp, GPU_OPERATOR_TIME requestedDt)
{
    DeviceState& s = *sp;
    const auto dt = ugkwp::particleResidentStepDt(s, requestedDt);
    const int n = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    const int low = s.reception.massGridLow;
    const bool exact = packingMassGridExact(low, s.reception.massGridHigh, n);
    const bool compact = compactPackingFlights(s, exact, dt);
    const int count = compact ? s.reception.crossings[0] : n;
    for (int k = blockIdx.x*blockDim.x + threadIdx.x; k < count; k += blockDim.x*gridDim.x)
    {
        const int i = compact ? s.reception.crossings[1 + k] : k;
        if (compact ? i<0 : s.pStatus[i]!=1) continue;
        const int c = s.pCellId[i];
        if (!compact && (c < 0 || c >= s.nCells)) continue;
#if GPU_OPERATOR_THERMAL
        if (!compact && s.pStuck[i] != 0) continue;
#endif
        const GPU_OPERATOR_REAL m = mobilePackingParcelMass(s, i);
        accumulatePackingFlight(s, i, c, dt, m, low, exact);
    }
}

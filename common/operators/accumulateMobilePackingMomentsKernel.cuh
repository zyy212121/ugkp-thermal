#pragma once
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"
#if GPU_OPERATOR_THERMAL
#include "GpuPackingPreviewPlanes.cuh"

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
#endif

template<bool SommerfeldEnabled, bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&, int, GPU_OPERATOR_TIME);

__device__ __forceinline__ GPU_OPERATOR_REAL mobilePackingParcelMass(const DeviceState& s, int i)
{
    const GPU_OPERATOR_REAL raw = s.pm[i];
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
    const int flight = trackOneParticleLocalFaceWalk<false, true>(s, i, dt);
    if (s.reception.next) s.reception.next[i] = flight;
    const int destination = flight == ugkp::PackingReception::insideDonor ? c : flight;
    if (destination < 0) return;
    if (exact) addCertifiedPackingMass(s.reception.mass, destination, m, low);
    else addPackingMass(s.mobilePackingPredictedMass + destination, m, low);
}

__global__ void accumulateMobilePackingMomentsKernel(DeviceState* sp, const GPU_OPERATOR_TIME requestedDt,
    int* const mobileCountsForUnsortedDirectory)
{
    DeviceState& s = *sp;
    const auto dt = ugkwp::particleResidentStepDt(s, requestedDt);
    const int nParticles =
        clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    const int low=s.reception.massGridLow, high=s.reception.massGridHigh;
    const bool exact=packingMassGridExact(low,high,nParticles);
    const bool exactNative=packingMassGridExact<GPU_OPERATOR_REAL>(low,high,nParticles);
    const bool compact = compactPackingFlights(s, exact, dt);
    for
    (
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        i < nParticles;
        i += blockDim.x*gridDim.x
    )
    {
        if (s.pStatus[i] != 1)
        {
            continue;
        }
        const int c = s.pCellId[i];
        if (c < 0 || c >= s.nCells)
        {
            continue;
        }
        const GPU_OPERATOR_REAL m = mobilePackingParcelMass(s, i);
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i] != 0)
        {
            if (s.reception.next) s.reception.next[i]=c;
            if (exact) addCertifiedPackingMass(s.reception.mass,c,m,low);
            if (exactNative) addCertifiedPackingMass(s.packingStuckRho,c,m,low);
            else addPackingMass(s.packingStuckRho+c,m,low);
            continue;
        }
#endif
        if (exactNative) addCertifiedPackingMass(s.mobilePackingRho,c,m,low);
        else addPackingMass(s.mobilePackingRho+c,m,low);
        if (mobileCountsForUnsortedDirectory) atomicAdd(&mobileCountsForUnsortedDirectory[c], 1);
        if constexpr (!splitPackingFlightPreview)
        {
            accumulatePackingFlight(s, i, c, dt, m, low, exact);
            continue;
        }
        if (!compact) continue;
        const auto x1 = s.px[i] + GPU_OPERATOR_G(0.5)*(s.puxOld[i] + s.pux[i])*dt;
        const auto y1 = s.py[i] + GPU_OPERATOR_G(0.5)*(s.puyOld[i] + s.puy[i])*dt;
        const auto z1 = s.pz[i] + GPU_OPERATOR_G(0.5)*(s.puzOld[i] + s.puz[i])*dt;
#if GPU_OPERATOR_THERMAL
        if (packingPreviewInside(s, c, x1, y1, z1))
#else
        if (pointInsideCell(s, c, x1, y1, z1))
#endif
        {
            if (s.reception.next) s.reception.next[i] = ugkp::PackingReception::insideDonor;
            addCertifiedPackingMass(s.reception.mass, c, m, low);
        }
        else
        {
            int* list = s.reception.crossings;
            list[1 + atomicAdd(list, 1)] = i;
        }
    }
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
        if (!compact && s.pStatus[i] != 1) continue;
        const int c = s.pCellId[i];
        if (!compact && (c < 0 || c >= s.nCells)) continue;
#if GPU_OPERATOR_THERMAL
        if (!compact && s.pStuck[i] != 0) continue;
#endif
        const GPU_OPERATOR_REAL m = mobilePackingParcelMass(s, i);
        accumulatePackingFlight(s, i, c, dt, m, low, exact);
    }
}

#pragma once

// The face pressure specifies a change of volume flux. A cell-mean
// concentration cannot convert it into parcel motion across a thin sheet.
// Invert the mass-weighted crossing response of the proposed pressure kick.
__device__ int packingCellPlane(const DeviceState& s, int c, int face)
{
    if (c < 0 || c >= s.nCells) return -1;
    const int begin = s.cellPlaneStart[c];
    for (int j = 0; j < s.cellPlaneCount[c]; ++j)
        if (s.cellFaceId[begin+j] == face) return begin+j;
    return -1;
}

struct PackingEndpoint
{
    GPU_OPERATOR_GEOMETRY x, y, z;
};

__device__ PackingEndpoint packingEndpoint
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick,
    GpuTime dt, GpuReal gain
)
{
    const int i = kick.particle;
    // Reproduce the two rounded velocity stores and the midpoint in the tracker.
    const GpuReal dx = gain*kick.dx, dy = gain*kick.dy, dz = gain*kick.dz;
    const auto vx = GPU_OPERATOR_G(0.5)*((s.puxOld[i]+dx)+(s.pux[i]+dx));
    const auto vy = GPU_OPERATOR_G(0.5)*((s.puyOld[i]+dy)+(s.puy[i]+dy));
    const auto vz = GPU_OPERATOR_G(0.5)*((s.puzOld[i]+dz)+(s.puz[i]+dz));
    return {s.px[i]+dt*vx, s.py[i]+dt*vy, s.pz[i]+dt*vz};
}

__device__ auto packingDistance(const DeviceState& s, int plane, PackingEndpoint p)
{
    return facePlaneDistance(s, plane, p.x, p.y, p.z);
}

__device__ bool packingEndpointOutside
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int plane,
    GpuTime dt, GpuReal gain, GPU_OPERATOR_GEOMETRY tolerance
)
{
    return packingDistance(s, plane, packingEndpoint(s, kick, dt, gain)) > tolerance;
}

// Every rounded coordinate is monotone in gain, even when the three terms
// of the plane projection move in opposite directions. Its favourable box
// corner bounds the tracker distance using exactly the tracker's dot product.
__device__ PackingEndpoint packingFavourableCorner
(
    const DeviceState& s, int plane, bool outside, PackingEndpoint a, PackingEndpoint b
)
{
    return {
        (s.planeNx[plane] > 0) == outside ? fmax(a.x,b.x) : fmin(a.x,b.x),
        (s.planeNy[plane] > 0) == outside ? fmax(a.y,b.y) : fmin(a.y,b.y),
        (s.planeNz[plane] > 0) == outside ? fmax(a.z,b.z) : fmin(a.z,b.z)
    };
}

__device__ bool packingMayChangeCrossing
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int cell, GpuTime dt
)
{
    if (kick.dx == 0 && kick.dy == 0 && kick.dz == 0) return false;
    const auto free = packingEndpoint(s,kick,dt,0);
    const auto full = packingEndpoint(s,kick,dt,1);
    const auto tol = cellClassificationTolerance(s,cell);
    const int begin = s.cellPlaneStart[cell], end = begin+s.cellPlaneCount[cell];
    for (int plane=begin; plane<end; ++plane)
    {
        const int face=s.cellFaceId[plane];
        const auto flux=s.solidPressurePhiMomX[face];
        if (flux == 0) continue;
        const bool outside=(flux>0) == (s.faceOwner[face]==cell);
        const auto corner=packingFavourableCorner(s,plane,outside,free,full);
        if ((packingDistance(s,plane,corner)>tol)==outside
         && (packingDistance(s,plane,free)>tol)!=outside) return true;
    }
    return false;
}

__device__ unsigned packingRank(float x) { return __float_as_uint(x); }
__device__ unsigned long long packingRank(double x) { return __double_as_longlong(x); }
__device__ float packingValue(unsigned u) { return __uint_as_float(u); }
__device__ double packingValue(unsigned long long u) { return __longlong_as_double(u); }

// On a plane with competing rounded components the predicate can change
// more than once. Skip an interval only when its entire box excludes the
// required classification. Visit the remaining ordered ranks left to right.
__device__ __noinline__ GpuReal packingFirstMixedGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int plane,
    GpuTime dt, GPU_OPERATOR_GEOMETRY tol, bool outside, GpuReal lower, GpuReal upper
)
{
    auto first = packingRank(lower)+1;
    const auto last = packingRank(upper);
    while (first <= last)
    {
        const auto a = packingEndpoint(s,kick,dt,packingValue(first));
        if ((packingDistance(s,plane,a)>tol)==outside) return packingValue(first);
        auto right = last;
        while (right > first)
        {
            const auto b = packingEndpoint(s,kick,dt,packingValue(right));
            const auto corner = packingFavourableCorner(s,plane,outside,a,b);
            if ((packingDistance(s,plane,corner)>tol)!=outside) break;
            right = first+(right-first)/2;
        }
        first = right+1;
    }
    return GPU_R(0.0);
}

__device__ __noinline__ GpuReal packingFirstPlaneGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int plane,
    GpuTime dt, GPU_OPERATOR_GEOMETRY tol, bool outside, GpuReal lower, GpuReal upper,
    PackingEndpoint a, PackingEndpoint b
)
{
    const auto corner = packingFavourableCorner(s,plane,outside,a,b);
    const auto db = packingDistance(s,plane,b);
    if ((packingDistance(s,plane,corner)>tol)!=outside) return GPU_R(0.0);
    // The signed projection is monotone if every non-constant contribution
    // moves towards the required classification.
    const bool monotone = (s.planeNx[plane]==0 || corner.x==b.x)
                       && (s.planeNy[plane]==0 || corner.y==b.y)
                       && (s.planeNz[plane]==0 || corner.z==b.z);
    const auto da = packingDistance(s,plane,a);
    auto low = packingRank(lower), high = packingRank(upper);
    if ((db>tol)==outside)
    {
        const GpuReal guess = static_cast<GpuReal>(
            lower+(upper-lower)*((tol-da)/(db-da)));
        if (guess > lower && guess < upper)
        {
            const auto rank = packingRank(guess);
            if (packingEndpointOutside(s,kick,plane,dt,guess,tol)==outside) high=rank;
            else if (monotone) low=rank;
            if (monotone)
            {
                const auto near = high==rank ? rank-1 : rank+1;
                if (near>low && near<high)
                {
                    if (packingEndpointOutside(s,kick,plane,dt,packingValue(near),tol)==outside)
                        high=near;
                    else low=near;
                }
            }
        }
    }
    if (!monotone)
        return packingFirstMixedGain(s,kick,plane,dt,tol,outside,lower,packingValue(high));
    // IEEE positive finite values have the same order as their unsigned bit
    // patterns. This includes subnormals and spans the full exponent range.
    while (high-low>1)
    {
        const auto mid=low+(high-low)/2;
        if (packingEndpointOutside(s,kick,plane,dt,packingValue(mid),tol)==outside)
            high=mid;
        else low=mid;
    }
    return packingValue(high);
}

__device__ GpuReal packingRealizedParcelGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick,
    int cell, GpuTime dt, GpuReal maximum
)
{
    if (!(maximum>0)) return GPU_R(0.0);
    const int begin=s.cellPlaneStart[cell], end=begin+s.cellPlaneCount[cell];
    const auto tol=cellClassificationTolerance(s,cell);
    const auto free=packingEndpoint(s,kick,dt,0);
    const auto cap=packingEndpoint(s,kick,dt,maximum);
    GpuReal gain=GPU_R(0.0);
    auto current=free;
    // A failed constraint proves that no admissible gain precedes its next
    // satisfying rank. Recheck earlier faces after advancing the gain.
    for (;;)
    {
        const auto previous=gain;
        for (int plane=begin; plane<end; ++plane)
        {
            const int face=s.cellFaceId[plane];
            const bool freeOutside=packingDistance(s,plane,free)>tol;
            const auto flux=s.solidPressurePhiMomX[face];
            bool target=freeOutside;
            if (flux!=0 && ((flux>0)==(s.faceOwner[face]==cell))!=freeOutside)
            {
                // Only this face's trial paid for an extra directed crossing.
                // A smaller gain from a different face can cross a rounded
                // oblique plane even when the approved trial did not.
                const GpuReal approved = s.packingFaceResponse[face];
                const auto endpoint = approved == maximum
                    ? cap : packingEndpoint(s, kick, dt, approved);
                target = packingDistance(s, plane, endpoint) > tol;
            }
            if ((gain==0 ? freeOutside : packingDistance(s,plane,current)>tol)==target) continue;
            if (!(gain<maximum)) return GPU_R(0.0);
            gain=packingFirstPlaneGain(s,kick,plane,dt,tol,target,gain,maximum,current,cap);
            if (!(gain>0)) return GPU_R(0.0);
            current=packingEndpoint(s,kick,dt,gain);
        }
        if (gain==previous) return gain;
    }
}

__device__ GpuReal packingFaceGain(const DeviceState& s, int face, GpuTime dt)
{
    const GpuReal flux = s.solidPressurePhiMomX[face];
    if (flux == GPU_R(0.0)) return GPU_R(1.0);

    __shared__ int planes[2], counts[2], starts[2];
    __shared__ GPU_OPERATOR_GEOMETRY tolerance[2];
    __shared__ GpuReal partialMass[32], lower, upper, trial;
    __shared__ bool done;
    const int cells[] = {s.faceOwner[face], s.faceNeighbour[face]};
    const GpuReal budget = static_cast<GpuReal>(fabs(flux)*dt*s.rhoSolid);
    if (threadIdx.x == 0)
    {
        lower = GPU_R(0.0);
        upper = trial = GPU_R(1.0);
        done = false;
        for (int side = 0; side < 2; ++side)
        {
            const int c = cells[side];
            planes[side] = packingCellPlane(s, c, face);
            counts[side] = planes[side] >= 0 && s.mobilePackingCorrectionCellMask[c]
                ? s.packingCellCount[c] : 0;
            starts[side] = counts[side] ? s.packingCellBegin[c] : 0;
            tolerance[side] = counts[side] ? cellClassificationTolerance(s, c) : 0;
        }
    }
    __syncthreads();
    // Trial zero is always feasible. Retain an explicitly checked lower
    // endpoint even when a group of coincident parcels crosses as a unit.
    constexpr int digits = sizeof(GpuReal) == sizeof(float) ? FLT_MANT_DIG : DBL_MANT_DIG;
    for (int iteration = 0; iteration <= digits; ++iteration)
    {
        GpuReal mass[1] = {};
        for (int side = 0; side < 2; ++side)
        {
            const bool outward = (flux > 0) == (side == 0);
            for (int k = threadIdx.x; k < counts[side]; k += blockDim.x)
            {
                const auto kick = s.packingParcelKicks[starts[side]+k];
                const bool freeOutside = packingEndpointOutside(
                    s, kick, planes[side], dt, GPU_R(0.0), tolerance[side]);
                if (freeOutside == outward) continue;
                const bool trialOutside = packingEndpointOutside(
                    s, kick, planes[side], dt, trial, tolerance[side]);
                if (trialOutside == outward) mass[0] += s.pm[kick.particle];
            }
        }
        blockReduceComponentSums<1>(mass, partialMass);
        if (threadIdx.x == 0)
        {
            if (mass[0] <= budget) lower = trial;
            else upper = trial;
            trial = lower + GPU_R(0.5)*(upper-lower);
            done = !(trial > lower && trial < upper);
        }
        __syncthreads();
        if (done) break;
    }
    const GpuReal gain = lower;
    __syncthreads();
    return gain;
}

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
    const auto shift=particleFlightShift(s,i);
    const auto vx = GPU_OPERATOR_G(0.5)*flightVelocitySum(s.puxOld[i]+dx,s.pux[i]+dx,shift.x);
    const auto vy = GPU_OPERATOR_G(0.5)*flightVelocitySum(s.puyOld[i]+dy,s.puy[i]+dy,shift.y);
    const auto vz = GPU_OPERATOR_G(0.5)*flightVelocitySum(s.puzOld[i]+dz,s.puz[i]+dz,shift.z);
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

// At a fixed gain g the exact signed plane distance minus its threshold
// is a + b*g. Bound each rounded distance separately, including the
// position-only shift. The upper envelope is affine too: two strictly
// negative endpoints exclude the entire interval, even with reversals.
__device__ __forceinline__ bool packingMixedBracket
(
    const DeviceState& s,const PackingParcelKick<GpuReal>& kick,int plane,
    GpuTime dt,GPU_OPERATOR_GEOMETRY tol,bool outside,GpuReal& lo,GpuReal& hi
)
{
    using R=std::numeric_limits<GpuReal>;
    using G=std::numeric_limits<GPU_OPERATOR_GEOMETRY>;
    if (!(lo>=0 && lo<hi && hi<=1 && dt>0)) return true;
    const int i=kick.particle;
    const auto shift=particleFlightShift(s,i);
    const double nx=s.planeNx[plane],ny=s.planeNy[plane],nz=s.planeNz[plane];
    const double sign=outside ? 1.0 : -1.0;
    double origin=-double(s.planeD[plane])-tol, speed=0, slope=0;
    double position=fabs(s.planeD[plane])+fabs(tol), staticSpeed=0,rate=0,normal=0;
    double largest=0;
    const auto axis=[&](double n,double x,double old,double u,double v,double k)
    {
        const double base=fabs(old)+fabs(u)+fabs(v);
        origin+=n*x;
        speed+=n*((old+u)+v);
        slope+=n*k;
        normal+=fabs(n);
        position+=fabs(n*x);
        staticSpeed+=fabs(n)*base;
        rate+=fabs(n*k);
        largest=fmax(largest,base+2*fabs(k));
    };
    axis(nx,s.px[i],s.puxOld[i],s.pux[i],shift.x,kick.dx);
    axis(ny,s.py[i],s.puyOld[i],s.puy[i],shift.y,kick.dy);
    axis(nz,s.pz[i],s.puzOld[i],s.puz[i],shift.z,kick.dz);
    // Four rounded velocity operations on the longest dependency path.
    // 5 unit roundoffs bound gamma_4. 64 geometry unit roundoffs cover
    // both plane evaluations, their coefficients and the bound itself.
    constexpr double geom=32.0*G::epsilon();
    constexpr double vel=2.5*R::epsilon()+geom;
    if (!(largest<R::max()/8 && dt*largest<G::max()/8
        && position+dt*(staticSpeed+rate)<G::max()/8)) return true;
    const double a=sign*(origin+0.5*dt*speed),b=sign*dt*slope;
    const double p=geom*position+dt*(0.5*vel*staticSpeed+32.0*R::min()*normal)
        +64.0*G::min()*(1+normal);
    const double q=vel*dt*rate;
    const double offset=a+p,delta=b+q;
    const bool left=offset+delta*lo<0, right=offset+delta*hi<0;
    if (left && right) return false;
    if (left!=right && delta!=0)
    {
        const auto root=GpuReal(-offset/delta);
        if (root>lo && root<hi)
        {
            const auto cut=packingValue(packingRank(root)+(left ? -1 : 1));
            if (cut>lo && cut<hi && offset+delta*cut<0)
            {
                if (left) lo=cut;
                else hi=cut;
            }
        }
    }
    // The other end can also be shortened by an actual witness.
    if (b>q && a-p+(b-q)*hi>0)
    {
        const auto trial=GpuReal((p-a)/(b-q));
        if (trial>lo && trial<hi && packingEndpointOutside(s,kick,plane,dt,trial,tol)==outside)
            hi=trial;
    }
    return true;
}


enum class PackingGainSearch { lane, warp, grid, finishWarp };

// One unresolved parcel per warp. The lanes test consecutive disjoint
// (left,right] intervals. A possible hit keeps the first undecided interval
// and everything after it; only singletons can yield a final rank.
__device__ __noinline__ GpuReal packingWideMixedGain
(
    const DeviceState& s,const PackingParcelKick<GpuReal>& kick,int plane,GpuTime dt,
    GPU_OPERATOR_GEOMETRY tol,bool outside,GpuReal lower,GpuReal upper,bool mayDefer
)
{
    using Rank=decltype(packingRank(lower));
    const Rank lane=threadIdx.x%warpSize;
    auto first=packingRank(lower);
    const auto last=packingRank(upper);
    auto span=last-first;
    int rounds=0;
    while (first<last)
    {
        if (mayDefer && ++rounds==warpSize*warpSize) return GpuReal(-1);
        const auto available=last-first;
        const auto limit=(available+warpSize-1)/warpSize;
        const auto width=span<limit ? span : limit;
        const auto start=lane*width;
        const auto stop=start+width;
        const auto right=first+(stop<available ? stop : available);
        const auto b=packingEndpoint(s,kick,dt,packingValue(right));
        bool possible=false;
        if (start<available)
        {
            const auto left=first+start;
            if (right-left==1) possible=(packingDistance(s,plane,b)>tol)==outside;
            else
            {
                const auto a=packingEndpoint(s,kick,dt,packingValue(left));
                const auto corner=packingFavourableCorner(s,plane,outside,a,b);
                possible=(packingDistance(s,plane,corner)>tol)==outside;
            }
        }
        const unsigned hits=__ballot_sync(0xffffffffu,possible);
        if (hits)
        {
            first+=Rank(__ffs(hits)-1)*width;
            if (width==1 || last-first==1) return packingValue(first+1);
            span=width>warpSize ? (width+warpSize-1)/warpSize : width/2;
        }
        else
        {
            const auto advance=width*warpSize;
            first+=advance<available ? advance : available;
            span=width*2;
        }
    }
    return GpuReal(0);
}

// For a nearly tangential kick a single warp can have millions of ranks
// left to disprove. Partition (lo,hi] in rank order, then elect the first
// warp that actually found a crossing. The face folds have retired.
__device__ __noinline__ GpuReal packingGridMixedGain
(
    const DeviceState& s,const PackingParcelKick<GpuReal>& kick,int plane,GpuTime dt,
    GPU_OPERATOR_GEOMETRY tol,bool outside,GpuReal lo,GpuReal hi
)
{
    const auto grid=packingCg::this_grid();
    const int thread=blockIdx.x*blockDim.x+threadIdx.x;
    const int warp=thread/warpSize,warps=gridDim.x*blockDim.x/warpSize;
    int* const winner=s.packingWorkCounts+5;
    if (thread==0) *winner=warps;
    grid.sync();
    const auto first=packingRank(lo),last=packingRank(hi);
    const auto width=(last-first+warps-1)/warps;
    const auto left=first+warp*width;
    GpuReal result=0;
    if (left<last)
    {
        const auto right=left+width<last ? left+width : last;
        result=packingWideMixedGain(s,kick,plane,dt,tol,outside,
            packingValue(left),packingValue(right),false);
        if (result>0 && threadIdx.x%warpSize==0) atomicMin(winner,warp);
    }
    grid.sync();
    if (threadIdx.x%warpSize==0 && (*winner==warp || (*winner==warps && warp==0)))
        s.packingSectionMass[0]=result;
    grid.sync();
    return s.packingSectionMass[0];
}

// On a plane with competing rounded components the predicate can change
// more than once. Skip an interval only when its entire box excludes the
// required classification. Visit the remaining ordered ranks left to right.
__device__ __noinline__ GpuReal packingFirstMixedGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int plane,
    GpuTime dt, GPU_OPERATOR_GEOMETRY tol, bool outside, GpuReal lower, GpuReal upper,
    PackingGainSearch search
)
{
    if (!packingMixedBracket(s,kick,plane,dt,tol,outside,lower,upper)) return GpuReal(0);
    if (search==PackingGainSearch::grid)
        return packingGridMixedGain(s,kick,plane,dt,tol,outside,lower,upper);
    if (search!=PackingGainSearch::lane)
        return packingWideMixedGain(s,kick,plane,dt,tol,outside,lower,upper,search==PackingGainSearch::warp);
    int iterations=0;
    auto first = packingRank(lower)+1;
    const auto last = packingRank(upper);
    if (first > last) return GPU_R(0.0);
    auto a = packingEndpoint(s,kick,dt,packingValue(first));
    if ((packingDistance(s,plane,a)>tol)==outside) return packingValue(first);
    auto span = last-first;
    while (first < last)
    {
        // Negative is a scheduling request, never a physical gain.
        if (++iterations==warpSize*warpSize) return GpuReal(-1);
        const auto width = span < last-first ? span : last-first;
        const auto right = first+width;
        const auto b = packingEndpoint(s,kick,dt,packingValue(right));
        if (width == 1)
        {
            if ((packingDistance(s,plane,b)>tol)==outside) return packingValue(right);
        }
        else
        {
            const auto corner = packingFavourableCorner(s,plane,outside,a,b);
            if ((packingDistance(s,plane,corner)>tol)==outside)
            {
                span = width/2;
                continue;
            }
        }
        first = right;
        a = b;
        span = width*2;
    }
    return GPU_R(0.0);
}

__device__ __noinline__ GpuReal packingFirstPlaneGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int plane,
    GpuTime dt, GPU_OPERATOR_GEOMETRY tol, bool outside, GpuReal lower, GpuReal upper,
    PackingEndpoint a, PackingEndpoint b, PackingGainSearch search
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
        return packingFirstMixedGain(s,kick,plane,dt,tol,outside,lower,packingValue(high),search);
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

// A mesh may split a flat interface into several faces. Only identical
// oriented planes impose the same geometric constraint.
__device__ inline bool packingSamePlane(const DeviceState& s,int p,int q)
{
    return s.planeNx[p]==s.planeNx[q] && s.planeNy[p]==s.planeNy[q]
        && s.planeNz[p]==s.planeNz[q] && s.planeD[p]==s.planeD[q];
}

__device__ GpuReal packingRealizedParcelGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick,
    int cell, GpuTime dt, GpuReal maximum, int& contactPlane, bool& joint, PackingGainSearch search
)
{
    if (!(maximum>0)) return GPU_R(0.0);
    const int begin=s.cellPlaneStart[cell], end=begin+s.cellPlaneCount[cell];
    const auto tol=cellClassificationTolerance(s,cell);
    const auto free=packingEndpoint(s,kick,dt,0);
    const auto cap=packingEndpoint(s,kick,dt,maximum);
    GpuReal gain=GPU_R(0.0);
    auto current=free;
    int contacts=0;
    bool recoil=false;
    unsigned targets=0;
    const bool cached=end-begin<=std::numeric_limits<unsigned>::digits;
    int checkEnd=end;
    // A failed constraint proves that no admissible gain precedes its next
    // satisfying rank. Recheck earlier faces after advancing the gain.
    for (;;)
    {
        const auto previous=gain;
        int lastUpdate=begin;
        for (int plane=begin; plane<checkEnd; ++plane)
        {
            bool target;
            bool freeOutside=false;
            if (previous>0 && cached)
                target=(targets>>(plane-begin))&1u;
            else
            {
                const int face=s.cellFaceId[plane];
                freeOutside=packingDistance(s,plane,free)>tol;
                const auto flux=s.solidPressurePhiMomX[face];
                target=freeOutside;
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
                if (cached && target) targets|=1u<<(plane-begin);
                if (previous==0 && target!=freeOutside)
                {
                    if (!contacts)
                    {
                        contactPlane=freeOutside ? plane : ~plane;
                        contacts=1;
                    }
                    else if (contacts==1)
                    {
                        const int q=contactPlane<0 ? ~contactPlane : contactPlane;
                        if (!packingSamePlane(s,plane,q)
                            || (freeOutside && s.cellFaceNeighbor[plane]!=s.cellFaceNeighbor[q]))
                            ++contacts;
                    }
                    recoil|=!freeOutside;
                }
            }
            if ((gain==0 ? freeOutside : packingDistance(s,plane,current)>tol)==target) continue;
            if (!(gain<maximum)) return GPU_R(0.0);
            gain=packingFirstPlaneGain(s,kick,plane,dt,tol,target,gain,maximum,current,cap,search);
            if (gain<0) return gain;
            if (!(gain>0)) return GPU_R(0.0);
            current=packingEndpoint(s,kick,dt,gain);
            lastUpdate=plane+1;
            checkEnd=end;
        }
        checkEnd=lastUpdate;
        if (gain==previous)
        {
            joint=contacts>1;
            if (!recoil || !(gain<maximum)) return gain;
            // The impulse conversion and shared bed recoil can round.
            // Stay within the approved budget and keep every plane on the
            // same side, even when an oblique predicate is non-monotone.
            const GpuReal guard=fmin(maximum,gain*(GPU_R(1.0)
                +GPU_R(4.0)*std::numeric_limits<GpuReal>::epsilon()));
            const auto trial=packingEndpoint(s,kick,dt,guard);
            for (int p=begin;p<end;++p)
            {
                const bool expected=cached ? ((targets>>(p-begin))&1u)!=0 : packingDistance(s,p,current)>tol;
                if (expected!=(packingDistance(s,p,trial)>tol)) return gain;
            }
            return guard;
        }
    }
}

// The final trial satisfies every face predicate. A different endpoint
// classification therefore identifies exactly the paid pressure contacts.
struct PackingPressureFaces
{
    PackingEndpoint free, trial;
    GPU_OPERATOR_GEOMETRY tolerance;
    __device__ int target(const DeviceState& s,int c,int p) const
    {
        const bool out=packingDistance(s,p,free)>tolerance;
        if (out==(packingDistance(s,p,trial)>tolerance)) return -1;
        return out ? s.cellFaceNeighbor[p] : c;
    }
};

__device__ inline PackingPressureFaces packingPressureFaces
(const DeviceState& s,const PackingParcelKick<GpuReal>& kick,int c,GpuTime dt,GpuReal gain)
{
    return {packingEndpoint(s,kick,dt,0),packingEndpoint(s,kick,dt,gain),
            cellClassificationTolerance(s,c)};
}

// Certify a constant classification throughout the remaining gain interval.
// Rounded endpoints are coordinatewise monotone. Both corners use the same
// plane evaluation as transport, including on oblique faces with mixed signs.
__device__ int packingIntervalContribution
(
    const DeviceState& s, int plane, bool outward, GPU_OPERATOR_GEOMETRY tolerance,
    PackingEndpoint a, PackingEndpoint b
)
{
    const auto favourable = packingFavourableCorner(s,plane,outward,a,b);
    const auto adverse = packingFavourableCorner(s,plane,!outward,a,b);
    const auto best = packingDistance(s,plane,favourable);
    const auto worst = packingDistance(s,plane,adverse);
    if (!isfinite(best) || !isfinite(worst) || !isfinite(tolerance)) return -1;
    if ((best>tolerance)!=outward) return 0;
    if ((worst>tolerance)==outward) return 1;
    return -1;
}

struct PackingFaceSide
{
    int plane;
    bool outward;
    GPU_OPERATOR_GEOMETRY tolerance;
};

__device__ PackingFaceSide packingFaceSide(const DeviceState& s, int face, int orientedPlane)
{
    const bool owner = orientedPlane >= 0;
    const int c = owner ? s.faceOwner[face] : s.faceNeighbour[face];
    return {owner ? orientedPlane : ~orientedPlane, (s.solidPressurePhiMomX[face] > 0) == owner,
        cellClassificationTolerance(s, c)};
}

__device__ int packingKickTrend(const DeviceState& s, const PackingFaceSide& side, const PackingParcelKick<GpuReal>& kick)
{
    if (!isfinite(kick.dx) || !isfinite(kick.dy) || !isfinite(kick.dz)) return -1;
    const GpuReal k[3] = {kick.dx, kick.dy, kick.dz};
    const GPU_OPERATOR_GEOMETRY n[3] = {s.planeNx[side.plane], s.planeNy[side.plane], s.planeNz[side.plane]};
    bool towards = false, away = false;
    #pragma unroll
    for (int i = 0; i < 3; ++i)
        if (n[i] != 0 && k[i] != 0) (((n[i] > 0) == (k[i] > 0)) == side.outward ? towards : away) = true;
    return towards ? (away ? -1 : 1) : 0;
}

// When every positive parcel alone exceeds the budget, the exact mass
// decision is a vote, regardless of the number of parcels.
__device__ GpuReal packingTileUnitMass
(
    const DeviceState& s, const PackingTileTask& task, int face, GpuTime dt,
    GpuReal budget, GpuReal* partials, bool& weighted
)
{
    const PackingFaceSide side = packingFaceSide(s, face, task.orientedPlane);
    GpuReal mass[1] = {};
    bool light = false;
    for (int k = task.range.begin + threadIdx.x; k < task.range.end; k += blockDim.x)
    {
        const auto kick = s.packingParcelKicks[k];
        if (kick.particle < 0) continue;
        const GpuReal m = s.pm[kick.particle];
        light = light || !(m==0 || (isfinite(m) && m>budget));
        if (packingKickTrend(s, side, kick) != 0
         && packingEndpointOutside(s, kick, side.plane, dt, GPU_R(0.0), side.tolerance) != side.outward
         && packingEndpointOutside(s, kick, side.plane, dt, GPU_R(1.0), side.tolerance) == side.outward)
            mass[0] += m;
    }
    blockReduceComponentSums<1>(mass, partials);
    weighted = __syncthreads_or(light);
    return mass[0];
}

__device__ void packingTileSectionMass
(
    const DeviceState& s, const PackingTileTask& task, int face, GpuTime dt,
    GpuReal lower, GpuReal upper, GpuReal* partials,
    GpuReal (&mass)[packingSectionNodes], bool& constant
)
{
    const PackingFaceSide side = packingFaceSide(s, face, task.orientedPlane);
    const GpuReal width = upper - lower;
    #pragma unroll
    for (int j = 0; j < packingSectionNodes; ++j) mass[j] = GPU_R(0.0);
    bool certified = true;
    for (int k = task.range.begin + threadIdx.x; k < task.range.end; k += blockDim.x)
    {
        const auto kick = s.packingParcelKicks[k];
        if (kick.particle < 0) continue;
        const int trend = packingKickTrend(s, side, kick);
        if (trend == 0) continue;
        const auto free = packingEndpoint(s,kick,dt,0);
        const auto df = packingDistance(s,side.plane,free);
        if ((df>side.tolerance)==side.outward) continue;
        const GpuReal m = s.pm[kick.particle];
        const auto b = packingEndpoint(s,kick,dt,upper);
        if (trend > 0)
        {
            const auto db = packingDistance(s,side.plane,b);
            if (isfinite(free.x) && isfinite(free.y) && isfinite(free.z)
             && isfinite(b.x) && isfinite(b.y) && isfinite(b.z)
             && isfinite(df) && isfinite(db) && isfinite(side.tolerance))
            {
                if ((db>side.tolerance)!=side.outward) continue;
                if (lower>0 && packingEndpointOutside(s,kick,side.plane,dt,lower,side.tolerance)==side.outward)
                {
                    #pragma unroll
                    for (int j = 0; j < packingSectionNodes; ++j) mass[j] += m;
                    continue;
                }
                certified = false;
                int low = 0, high = packingSectionNodes + 1;
                while (high - low > 1)
                {
                    const int node = (low + high)/2;
                    const GpuReal trial = lower + width*(GpuReal(node)/GpuReal(packingSectionNodes + 1));
                    if (packingEndpointOutside(s,kick,side.plane,dt,trial,side.tolerance)==side.outward) high = node;
                    else low = node;
                }
                #pragma unroll
                for (int j = 0; j < packingSectionNodes; ++j)
                    if (j + 1 >= high) mass[j] += m;
                continue;
            }
        }
        int crosses = -1;
        const auto a = lower==0 ? free : packingEndpoint(s,kick,dt,lower);
        if (isfinite(a.x) && isfinite(a.y) && isfinite(a.z)
         && isfinite(b.x) && isfinite(b.y) && isfinite(b.z))
            crosses = packingIntervalContribution(s,side.plane,side.outward,side.tolerance,a,b);
        if (crosses >= 0)
        {
            if (crosses)
            {
                #pragma unroll
                for (int j = 0; j < packingSectionNodes; ++j) mass[j] += m;
            }
            continue;
        }
        certified = false;
        #pragma unroll
        for (int j = 0; j < packingSectionNodes; ++j)
        {
            const GpuReal trial = lower + width*(GpuReal(j + 1)/GpuReal(packingSectionNodes + 1));
            if (packingEndpointOutside(s,kick,side.plane,dt,trial,side.tolerance)==side.outward)
                mass[j] += m;
        }
    }
    blockReduceComponentSums<packingSectionNodes>(mass, partials);
    constant = __syncthreads_and(certified);
}

__device__ bool packingTrialOver(GpuReal mass, GpuReal budget, bool useMass)
{
    const bool regularBudget = isfinite(budget) && budget>=0;
    return useMass || !regularBudget ? !(mass<=budget) : mass>0;
}

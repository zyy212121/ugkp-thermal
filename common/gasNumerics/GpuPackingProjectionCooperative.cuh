#include "GpuPrecisionTypes.H"
#ifndef UGKWP_GPU_PACKING_PROJECTION_COOPERATIVE_CUH
#define UGKWP_GPU_PACKING_PROJECTION_COOPERATIVE_CUH

#include <cooperative_groups.h>
#include "../gasTransport/MixtureParticleDirectory.cuh"
#include "../GpuPackingMassGrid.cuh"
#include "../GpuHardwareReductionTile.cuh"

namespace packingCg = cooperative_groups;

__device__ void addMobilePackingNeighbours
(
    const DeviceState& s, int cell, int* list, int* listCount, int* listed, int slotOffset = 0
)
{
    const int begin = s.cellPlaneStart[cell];
    const int end = begin + s.cellPlaneCount[cell];
    for (int plane = begin; plane < end; ++plane)
    {
        const int face = s.cellFaceId[plane];
        if (face < 0 || face >= s.nFaces) continue;
        const int owner = s.faceOwner[face], neighbour = s.faceNeighbour[face];
        if (neighbour < 0 || neighbour >= s.nCells) continue;
        const int other = owner == cell ? neighbour : owner;
        if (other < 0 || other >= s.nCells) continue;
        if (atomicCAS(&listed[other], 0, 1) == 0)
        {
            const int slot = atomicAdd(listCount, 1);
            list[slotOffset + slot] = other;
        }
    }
}

__device__ void initialiseMobilePackingCorrectionRegionDevice
(
    DeviceState& s,
    const int activeI,
    const int count
)
{
    const int c = s.mobilePackingActiveCellList[activeI];
    if (c < 0 || c >= s.nCells)
    {
        return;
    }
    if (activeI == 0)
    {
        *s.mobilePackingCorrectionCellCount = count;
    }
    s.mobilePackingCorrectionCellMask[c] = 1;
    s.mobilePackingCorrectionCellList[activeI] = c;
}

__device__ void computeMobilePackingFaceCorrectionFluxDevice
(
    DeviceState& s,
    const int f,
    const GpuReal* pressure,
    const GpuTime dt
)
{
    const int own = s.faceOwner[f];
    const int nei = s.faceNeighbour[f];
    const bool ownerPressureActive =
        own >= 0 && own < s.nCells
     && s.mobilePackingActiveCellMask[own] != 0;
    const bool neighbourPressureActive =
        nei >= 0 && nei < s.nCells
     && s.mobilePackingActiveCellMask[nei] != 0;
    if (!ownerPressureActive && !neighbourPressureActive)
    {
        s.solidPressurePhiMomX[f] = GPU_R(0.0);
        s.solidPressurePhiMomY[f] = GPU_R(0.0);
        s.solidPressurePhiMomZ[f] = GPU_R(0.0);
        s.solidPressurePhiEnergy[f] = GPU_R(0.0);
        return;
    }
    const GpuReal invRhoSolid = GPU_R(1.0)/clampMin(s.rhoSolid, OfVSmall);
    GpuReal solidVolumeFlux = GPU_R(0.0);
    GpuReal faceMobileFraction = GPU_R(0.0);
    GpuReal velocityCorrectionFlux = GPU_R(0.0);

    if (own >= 0 && own < s.nCells && nei >= 0 && nei < s.nCells)
    {
        const GpuReal a = clampMin
        (
            finiteOr(s.magSf[f]*s.deltaCoeffs[f], GPU_R(0.0)),
            GPU_R(0.0)
        );
        const GpuReal pressureOwn =
            clampMin(finiteOr(pressure[own], GPU_R(0.0)), GPU_R(0.0));
        const GpuReal pressureNei =
            clampMin(finiteOr(pressure[nei], GPU_R(0.0)), GPU_R(0.0));
        const GpuReal epsMobileOwn = clampMin
        (
            finiteOr(s.mobilePackingRho[own], GPU_R(0.0))*invRhoSolid,
            GPU_R(0.0)
        );
        const GpuReal epsMobileNei = clampMin
        (
            finiteOr(s.mobilePackingRho[nei], GPU_R(0.0))*invRhoSolid,
            GPU_R(0.0)
        );
        const GpuReal epsTotalOwn = clampMin
        (
            (finiteOr(s.mobilePackingRho[own], GPU_R(0.0))
           + finiteOr(s.packingStuckRho[own], GPU_R(0.0)))*invRhoSolid,
            GPU_R(0.0)
        );
        const GpuReal epsTotalNei = clampMin
        (
            (finiteOr(s.mobilePackingRho[nei], GPU_R(0.0))
           + finiteOr(s.packingStuckRho[nei], GPU_R(0.0)))*invRhoSolid,
            GPU_R(0.0)
        );
        const GpuReal w =
            clampRange(finiteOr(s.faceWeight[f], GPU_R(0.5)), GPU_R(0.0), GPU_R(1.0));
        faceMobileFraction = clampMin
        (
            w*epsMobileOwn + (GPU_R(1.0) - w)*epsMobileNei,
            GPU_R(0.0)
        );
        const GpuReal faceTotalFraction = clampMin
        (
            w*epsTotalOwn + (GPU_R(1.0) - w)*epsTotalNei,
            s.epsSMin
        );
        const GpuReal responseFraction = packingResponseFraction
        (
            s,
            own,
            nei,
            w
        );
        const GpuReal unconstrainedVolumeFlux = finiteOr
        (
            dt*invRhoSolid*a*(pressureOwn - pressureNei),
            GPU_R(0.0)
        );
        solidVolumeFlux = responseFraction*unconstrainedVolumeFlux;
        velocityCorrectionFlux = responseFraction > GPU_R(0.0)
          ? finiteOr
            (
                unconstrainedVolumeFlux/faceTotalFraction,
                GPU_R(0.0)
            )
          : GPU_R(0.0);
    }
    else if
    (
        own >= 0
     && own < s.nCells
     && s.gasBoundaryKind[f] == 0
    )
    {
        const GpuReal a = clampMin
        (
            finiteOr(s.magSf[f]*s.deltaCoeffs[f], GPU_R(0.0)),
            GPU_R(0.0)
        );
        const GpuReal pressureOwn =
            clampMin(finiteOr(pressure[own], GPU_R(0.0)), GPU_R(0.0));
        faceMobileFraction = clampMin
        (
            finiteOr(s.mobilePackingRho[own], GPU_R(0.0))*invRhoSolid,
            GPU_R(0.0)
        );
        const GpuReal faceTotalFraction = clampMin
        (
            (finiteOr(s.mobilePackingRho[own], GPU_R(0.0))
           + finiteOr(s.packingStuckRho[own], GPU_R(0.0)))*invRhoSolid,
            s.epsSMin
        );
        const GpuReal responseFraction = packingResponseFraction
        (
            s,
            own,
            -1,
            GPU_R(1.0)
        );
        const GpuReal unconstrainedVolumeFlux = finiteOr
        (
            dt*invRhoSolid*a*pressureOwn,
            GPU_R(0.0)
        );
        solidVolumeFlux = responseFraction*unconstrainedVolumeFlux;
        velocityCorrectionFlux = responseFraction > GPU_R(0.0)
          ? finiteOr
            (
                unconstrainedVolumeFlux/faceTotalFraction,
                GPU_R(0.0)
            )
          : GPU_R(0.0);
    }

    s.solidPressurePhiMomX[f] = solidVolumeFlux;
    s.solidPressurePhiMomY[f] = faceMobileFraction;
    s.solidPressurePhiMomZ[f] = GPU_R(0.0);
    s.solidPressurePhiEnergy[f] = velocityCorrectionFlux;
}

__device__ void reconstructMobilePackingVelocityCorrectionDevice
(
    DeviceState& s,
    const int activeI,
    const int* correctionCells
)
{
    const int c = correctionCells[activeI];
    GpuReal m00 = GPU_R(0.0);
    GpuReal m01 = GPU_R(0.0);
    GpuReal m02 = GPU_R(0.0);
    GpuReal m11 = GPU_R(0.0);
    GpuReal m12 = GPU_R(0.0);
    GpuReal m22 = GPU_R(0.0);
    GpuReal b0 = GPU_R(0.0);
    GpuReal b1 = GPU_R(0.0);
    GpuReal b2 = GPU_R(0.0);
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    for (int j = 0; j < count; ++j)
    {
        const int f = s.cellFaceId[start + j];
        if (f < 0 || f >= s.nFaces)
        {
            continue;
        }
        const GpuReal magSf = clampMin(finiteOr(s.magSf[f], GPU_R(0.0)), GPU_R(0.0));
        if (magSf <= OfVSmall)
        {
            continue;
        }
        const GpuReal nx = s.Sfx[f]/magSf;
        const GpuReal ny = s.Sfy[f]/magSf;
        const GpuReal nz = s.Sfz[f]/magSf;
        const GpuReal velocityCorrectionFlux =
            finiteOr(s.solidPressurePhiEnergy[f], GPU_R(0.0));
        m00 += nx*s.Sfx[f];
        m01 += nx*s.Sfy[f];
        m02 += nx*s.Sfz[f];
        m11 += ny*s.Sfy[f];
        m12 += ny*s.Sfz[f];
        m22 += nz*s.Sfz[f];
        b0 += nx*velocityCorrectionFlux;
        b1 += ny*velocityCorrectionFlux;
        b2 += nz*velocityCorrectionFlux;
    }

    const GpuReal trace = m00 + m11 + m22;
    if (!(trace > OfVSmall) || !finiteDevice(trace))
    {
        s.pressureDeltaMomX[c] = GPU_R(0.0);
        s.pressureDeltaMomY[c] = GPU_R(0.0);
        s.pressureDeltaMomZ[c] = GPU_R(0.0);
        return;
    }
    const GpuReal regularisation = GPU_R(1.0e-12)*trace;
    const GpuReal l00 = sqrt(fmax(m00 + regularisation, regularisation));
    const GpuReal l10 = m01/l00;
    const GpuReal l20 = m02/l00;
    const GpuReal l11 = sqrt
    (
        fmax(m11 + regularisation - l10*l10, regularisation)
    );
    const GpuReal l21 = (m12 - l20*l10)/l11;
    const GpuReal l22 = sqrt
    (
        fmax
        (
            m22 + regularisation - l20*l20 - l21*l21,
            regularisation
        )
    );

    const GpuReal y0 = b0/l00;
    const GpuReal y1 = (b1 - l10*y0)/l11;
    const GpuReal y2 = (b2 - l20*y0 - l21*y1)/l22;
    const GpuReal uz = y2/l22;
    const GpuReal uy = (y1 - l21*uz)/l11;
    const GpuReal ux = (y0 - l10*uy - l20*uz)/l00;
    s.pressureDeltaMomX[c] = finiteOr(ux, GPU_R(0.0));
    s.pressureDeltaMomY[c] = finiteOr(uy, GPU_R(0.0));
    s.pressureDeltaMomZ[c] = finiteOr(uz, GPU_R(0.0));
}

#include "GpuPackingFaceResponse.cuh"

// A flux budget bounds the normal impulse. It cannot pay for an
// unopposed velocity change. A complemented plane denotes a reaction
// against the parcel's own bed, with the contact normal reversed.
__device__ inline void queuePackingPressureImpulse
(
    DeviceState& s, const PackingParcelKick<GpuReal>& kick, int c, GpuTime dt,
    GpuReal approved, GpuReal realized=GPU_R(0.0), int contact=0
)
{
    auto& r=s.reception;
    const int i=kick.particle;
    if (!(approved>0) || !r.next) return;
    const bool changed=realized>0;
    const bool local=changed && contact<0;
    int p=local ? ~contact : contact;
    double excess=0;
    if (!changed)
    {
        const int target=r.next[i];
        if (target<0 || target==c) return;
        const auto endpoint=packingEndpoint(s,kick,dt,0);
        p=-1;
        GPU_OPERATOR_GEOMETRY hit=1;
        if (segmentEndpointInside(s,c,s.px[i],s.py[i],s.pz[i],endpoint.x,endpoint.y,endpoint.z,p,hit)
            || p<0 || s.cellFaceNeighbor[p]!=target || s.cellFaceKind[p]!=0) return;
        const int f=s.cellFaceId[p];
        const auto flux=s.faceOwner[f]==c ? s.solidPressurePhiMomX[f] : -s.solidPressurePhiMomX[f];
        if (!(flux<0)) return;
        excess=facePlaneDistance(s,p,endpoint.x,endpoint.y,endpoint.z)-cellClassificationTolerance(s,c);
    }
    const int target=local ? c : s.cellFaceNeighbor[p];
    if (target<0 || target>=s.nCells) return;
    const double normal=kick.dx*s.planeNx[p]+kick.dy*s.planeNy[p]+kick.dz*s.planeNz[p];
    const double limit=double(changed ? realized : approved)*(local ? normal : -normal);
    if (!(limit>0) || !isfinite(limit) || (!changed && !(excess>limit*dt))) return;
    r.crossings[1+i]=local ? ~p : p;
    r.bedRemaining[i]=limit;
    // Mark partial braking until the single pressure sweep consumes it.
    // This trial did not buy even a change on the braking plane.
    r.bucket[1+atomicAdd(r.bedActive,1)]=changed ? i : ~i;
    addPackingMassGroup(&r.bed[target].incoming,target,s.pm[i]);
}

// A negative remaining limit tags a joint trial. Keep its kick slot alive
// until pressure settlement instead of allocating another per-parcel array.
__device__ __noinline__ void queueJointPackingPressure
(DeviceState& s,int slot,int c,GpuTime dt,GpuReal gain)
{
    auto& r=s.reception;
    if (!r.next) return;
    const auto kick=s.packingParcelKicks[slot];
    const int i=kick.particle;
    const auto faces=packingPressureFaces(s,kick,c,dt,gain);
    const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    const double m=packingMassAsDouble(s.pm[i]);
    bool local=false;
    for (int p=begin;p<end;++p)
    {
        const int target=faces.target(s,c,p);
        if (target==c) local=true;
        else if (target>=0 && target<s.nCells)
        {
            // A parcel contributes its mass once per receiving bed, even
            // when the bed is reached along several distinct normals.
            bool seen=false;
            for (int q=begin;q<p;++q)
                if (s.cellFaceNeighbor[q]==target && faces.target(s,c,q)==target)
                { seen=true; break; }
            if (!seen) atomicAdd(&r.bed[target].incoming,m);
        }
    }
    if (local) atomicAdd(&r.bed[c].incoming,m);
    r.crossings[1+i]=slot;
    r.bedRemaining[i]=-double(gain);
    r.bucket[1+atomicAdd(r.bedActive,1)]=i;
}

__device__ bool applyMobilePackingCorrectionToParticleDevice
(
    DeviceState& s, const PackingParcelKick<GpuReal>& kick, const GpuTime dt, int slot,
    PackingGainSearch search
)
{
    if (kick.dx == 0 && kick.dy == 0 && kick.dz == 0) return false;
    const int i = kick.particle;
    const int c = s.pCellId[i];
    GpuReal gain = GPU_R(1.0);
    const int begin = s.cellPlaneStart[c];
    for (int j = 0; j < s.cellPlaneCount[c]; ++j)
    {
        const int plane = begin+j;
        const int face = s.cellFaceId[plane];
        const GpuReal faceGain = s.packingFaceResponse[face];
        if (faceGain >= gain) continue;
        const auto normalKick = kick.dx*s.planeNx[plane] + kick.dy*s.planeNy[plane]
            + kick.dz*s.planeNz[plane];
        const auto outwardFlux = s.faceOwner[face] == c
            ? s.solidPressurePhiMomX[face] : -s.solidPressurePhiMomX[face];
        if ((outwardFlux > 0 && normalKick > 0) || (outwardFlux < 0 && normalKick < 0))
            gain = faceGain;
    }
    int contact=0;
    bool joint=false;
    const auto realized=packingRealizedParcelGain(s,kick,c,dt,gain,contact,joint,search);
    if (realized<0) return true;
    if (search==PackingGainSearch::lane
     || (search==PackingGainSearch::grid ? blockIdx.x==0 && threadIdx.x==0 : threadIdx.x%warpSize==0))
    {
        if (joint) queueJointPackingPressure(s,slot,c,dt,realized);
        else queuePackingPressureImpulse(s,kick,c,dt,gain,realized,contact);
    }
    return false;
}

// Predict the full Jacobi history with zero off-diagonal pressure. Accept it
// only if the matrix proves that no seed receives another seed's pressure
// and every adjacent nonseed stays at zero for every predicted sweep.
__device__ bool independentPackingSweeps
(
    DeviceState& s, packingCg::grid_group grid, int thread, int stride, int seeds,
    GpuReal* predicted
)
{
    if (s.packingProjectionIterations < 2) return false;
    // These buffers are zero on entry. Reconstruction later overwrites the
    // seed pressure peaks and the parcel directory starts afresh.
    GpuReal* peak = s.pressureDeltaMomX;
    int* coupled = s.packingDirectorySize;
    int* flags = s.packingWorkCounts;
    if (thread==0) *flags=0;
    for (int i = thread; i < seeds; i += stride)
    {
        const int c = s.mobilePackingActiveCellList[i];
        const auto row = packingJacobiRow(s, c, s.mobilePackingActiveCellMask);
        if (!isfinite(row.diagonal) || row.neighbourSum != 0)
        {
            atomicExch(coupled, 1);
            continue;
        }
        if (row.diagonal <= OfVSmall) continue;
        const auto candidate = packingJacobiCandidate(packingProjectionRhs(s, c), row);
        GpuReal value = GPU_R(0.0), maximum = GPU_R(0.0);
        for (int k = 0; k < s.packingProjectionIterations; ++k)
        {
            const GpuReal next = relaxPackingJacobiValue(value, candidate);
            if (next == value) break;
            maximum = fmax(maximum, next);
            value = next;
        }
        predicted[c] = value;
        peak[c] = maximum;
    }
    grid.sync();
    if (*coupled!=0) return false;
    // Nonnegative face weights make the sum of the neighbour peaks an upper
    // bound in the same rounded row arithmetic. Outside the first ring every
    // neighbour is zero as long as this bound certifies the first ring.
    // Neighbour rows are independent reads of the completed seed peak.
    // A warp shares its seed; each lane evaluates complete rows in face order.
    const long long jobs = static_cast<long long>(seeds)*warpSize;
    for (long long job = thread; job < jobs; job += stride)
    {
        const int c = s.mobilePackingActiveCellList[job/warpSize];
        const int begin = s.cellPlaneStart[c], end = begin + s.cellPlaneCount[c];
        for (int j = begin + int(job%warpSize); j < end; j += warpSize)
        {
            const int f = s.cellFaceId[j];
            if (f < 0 || f >= s.nFaces) continue;
            const int other = s.faceOwner[f] == c ? s.faceNeighbour[f] : s.faceOwner[f];
            if (other < 0 || other >= s.nCells || s.mobilePackingActiveCellMask[other]) continue;
            const auto bound = packingJacobiRow(s, other, peak);
            if (!isfinite(bound.diagonal) || !isfinite(bound.neighbourSum)
                || (bound.diagonal > OfVSmall
                    && !(packingProjectionRhs(s, other) + bound.neighbourSum <= 0)))
                atomicExch(flags, 1);
        }
    }
    grid.sync();
    return *flags == 0;
}

enum class PackingKickDirectory { scan, full, split };

__device__ __forceinline__ bool packingKick
(
    DeviceState& s, const int i, const int c, const GpuTime dt, PackingParcelKick<GpuReal>& kick
)
{
    if (!mobilePackingParticleEligible(s, i)) return false;
    kick.particle = i;
    mobilePackingParticleVelocityCorrection(s, i, kick.dx, kick.dy, kick.dz);
    if (packingMayChangeCrossing(s, kick, c, dt)) return true;
    queuePackingPressureImpulse(s,kick,c,dt,GPU_R(1.0));
    return false;
}

__device__ __forceinline__ int packingKickRange
(
    const DeviceState& s, const int c, const PackingKickDirectory directory
)
{
    return directory == PackingKickDirectory::scan ? s.packingCellCount[c]
        : mixtureParticles::count(s, c, true, directory == PackingKickDirectory::split);
}

__device__ __forceinline__ int packingSideRange
(
    const DeviceState& s, const int c, const int plane
)
{
    return plane >= 0 && s.mobilePackingCorrectionCellMask[c]
        ? s.packingCellCount[c] : 0;
}

__device__ __forceinline__ int reservePackingWarpTasks(DeviceState& s, int* cursor, const int tasks)
{
    const int slot = threadIdx.x%warpSize == 0 ? atomicAdd(cursor, tasks) : 0;
    const int first = __shfl_sync(0xffffffffu, slot, 0);
    if (first < 0 || tasks > s.packingTaskCapacity - first) asm("trap;");
    return first;
}

__device__ __forceinline__ void writePackingWarpTiles
(
    DeviceState& s, const int first, const int workIndex, const int orientedPlane,
    const int begin, const int count, const int tile
)
{
    for (int k = int(threadIdx.x)%warpSize; k < reductionTileCount(count, tile); k+=warpSize)
    {
        s.packingTasks[first + k] = {workIndex, reductionTileRange(begin, begin + count, k, tile), orientedPlane};
    }
}

__device__ __forceinline__ int packingGridTile(const int population)
{
    if (population < 0) asm("trap;");
    return hardwareReductionTile(population, blockDim.x, gridDim.x, 1);
}

__device__ __forceinline__ void appendPackingCellTiles
(
    DeviceState& s, const int correctionCount, const PackingKickDirectory directory,
    const int globalThread, const int globalStride
)
{
    const int tile = packingGridTile(s.packingWorkCounts[3]);
    for (int a = globalThread/warpSize; a < correctionCount; a += globalStride/warpSize)
    {
        const int c = s.mobilePackingCorrectionCellList[a];
        const int count = packingKickRange(s, c, directory);
        const int tasks = reductionTileCount(count, tile);
        if (tasks == 0) continue;
        writePackingWarpTiles(s, reservePackingWarpTasks(s, s.packingWorkCounts, tasks),
            c, 0, s.packingCellBegin[c], count, tile);
    }
}

__device__ __forceinline__ GpuReal* packingSectionSlot(const DeviceState& s, const int task, const int cellTaskEnd)
{
    return s.packingSectionMass + static_cast<size_t>(task - cellTaskEnd)*packingSectionNodes;
}

template<int Nodes>
__device__ __forceinline__ void packingFoldSections
(
    const DeviceState& s, const PackingFaceWork<GpuReal>& w, const int cellTaskEnd,
    GpuReal* partials, GpuReal (&mass)[Nodes], bool& weighted
)
{
    #pragma unroll
    for (int j = 0; j < Nodes; ++j) mass[j] = GPU_R(0.0);
    bool light = false;
    for (int t = w.taskBegin + threadIdx.x; t < w.taskBegin + w.taskCount; t += blockDim.x)
    {
        const GpuReal* slot = packingSectionSlot(s, t, cellTaskEnd);
        #pragma unroll
        for (int j = 0; j < Nodes; ++j) mass[j] += slot[j];
        light = light || (s.packingTaskFlag[t] & 1);
    }
    blockReduceComponentSums<Nodes>(mass, partials);
    weighted = __syncthreads_or(light);
}

__global__ void completeMobilePackingProjectionCooperativeKernel
(
    DeviceState* sp,
    const GpuTime requestedDt,
    const PackingKickDirectory directory
)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    packingCg::grid_group grid = packingCg::this_grid();
    DeviceState& s = *sp;
    const int globalThread = blockIdx.x*blockDim.x + threadIdx.x;
    const int globalStride = blockDim.x*gridDim.x;
    const int seedCount =
        checkedMobilePackingCount(s, s.mobilePackingActiveCellCount);
    if constexpr (splitPackingFlightPreview)
    {
        if (!s.reception.deferInteriorFlight && s.reception.exactFlightMassReady &&
            (seedCount || s.reception.flightInventoryRequired))
        {
            const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
            for (int i=globalThread;i<n;i+=globalStride)
            {
                if (s.pStatus[i]!=1 || s.reception.next[i]!=ugkp::PackingReception::advancedInside) continue;
                const auto shift=particleFlightShift(s,i);
                s.px[i]=__dsub_rn(s.px[i],interiorDisplacement(flightVelocitySum(s.puxOld[i],s.pux[i],shift.x),dt));
                s.py[i]=__dsub_rn(s.py[i],interiorDisplacement(flightVelocitySum(s.puyOld[i],s.puy[i],shift.y),dt));
                s.pz[i]=__dsub_rn(s.pz[i],interiorDisplacement(flightVelocitySum(s.puzOld[i],s.puz[i],shift.z),dt));
                s.reception.next[i]=ugkp::PackingReception::insideDonor;
            }
        }
    }
    if (seedCount == 0)
    {
        return;
    }

    GpuReal* oldPressure = s.collisionalPressure;
    GpuReal* newPressure = s.pressureKickScale;
    int pressureActiveCount = seedCount;
    // Admissions for alternate sweeps use separate cumulative counters.
    // This leaves the completed counter immutable while every block reads it.
    // The correction count is available as scratch until reconstruction.
    int* appendCount = s.mobilePackingCorrectionCellCount;
    int* nextCount = s.mobilePackingActiveCellCount;
    int previousTotal = 0, previousOtherTotal = seedCount;
    const bool independent = independentPackingSweeps(s, grid, globalThread, globalStride, seedCount, newPressure);
    if (independent) oldPressure = newPressure;
    const int coupledSweeps = independent ? 0 : s.packingProjectionIterations;
    PackingWarpRow localRow;
    for (int iter = 0; iter < coupledSweeps; ++iter)
    {
        const bool expand = iter + 1 < s.packingProjectionIterations;
        const int slotOffset = pressureActiveCount - previousTotal;
        const auto publish=[&](int c,GpuReal value)
        {
            newPressure[c]=value;
            // The next sweep appends strictly after this immutable prefix.
            if (expand && value>0 && oldPressure[c]==0)
                addMobilePackingNeighbours(s,c,s.mobilePackingActiveCellList,
                    appendCount,s.mobilePackingActiveCellMask,slotOffset);
        };
        if (coupledSweeps>1 && blockDim.x%warpSize==0 && pressureActiveCount<=globalStride/warpSize)
        {
            const int index=globalThread/warpSize,lane=globalThread%warpSize;
            if (index<pressureActiveCount)
            {
                const auto value=localRow.advance(s,index,lane,oldPressure);
                if (lane==0) publish(localRow.cell,value);
            }
        }
        else
        {
            for (int i=globalThread;i<pressureActiveCount;i+=globalStride)
            {
                const int c=s.mobilePackingActiveCellList[i];
                publish(c,mobilePackingProjectedJacobiValue(s,c,oldPressure));
            }
        }
        grid.sync();
        if (expand)
        {
            const int total = checkedMobilePackingCount(s, appendCount);
            pressureActiveCount += total - previousTotal;
            previousTotal = previousOtherTotal;
            previousOtherTotal = total;
            int* swapCount = appendCount;
            appendCount = nextCount;
            nextCount = swapCount;
        }
        GpuReal* swap = oldPressure;
        oldPressure = newPressure;
        newPressure = swap;
    }

    for
    (
        int activeI = globalThread;
        activeI < pressureActiveCount;
        activeI += globalStride
    )
    {
        initialiseMobilePackingCorrectionRegionDevice
        (
            s,
            activeI,
            pressureActiveCount
        );
    }
    grid.sync();
    if (globalThread == 0)
    {
        *s.mobilePackingActiveCellCount = pressureActiveCount;
        *s.packingDirectorySize = 0;
    }
    // A nonzero pressure flux needs a positive endpoint pressure. Include
    // both adjacent cells for velocity reconstruction and face mass budgets.
    for (int i = globalThread; i < pressureActiveCount; i += globalStride)
    {
        const int c = s.mobilePackingActiveCellList[i];
        if (oldPressure[c] > 0)
        {
            addMobilePackingNeighbours(s, c, s.mobilePackingCorrectionCellList,
                s.mobilePackingCorrectionCellCount, s.mobilePackingCorrectionCellMask);
        }
    }
    grid.sync();

    for
    (
        int f = globalThread;
        f < s.nFaces;
        f += globalStride
    )
    {
        s.packingFaceResponse[f] = GPU_R(1.0);
        computeMobilePackingFaceCorrectionFluxDevice(s, f, oldPressure, dt);
    }
    grid.sync();

    const int correctionCount =
        checkedMobilePackingCount(s, s.mobilePackingCorrectionCellCount);
    for
    (
        int activeI = globalThread;
        activeI < correctionCount;
        activeI += globalStride
    )
    {
        reconstructMobilePackingVelocityCorrectionDevice
        (
            s,
            activeI,
            s.mobilePackingCorrectionCellList
        );
    }
    if (globalThread < 8) s.packingWorkCounts[globalThread] = 0;
    grid.sync();

    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    // Each cell owns a reserved range. Its count is reset here and then
    // records the number of eligible kicks written to the dense prefix.
    for (int a = globalThread; a < correctionCount; a += globalStride)
    {
        const int c = s.mobilePackingCorrectionCellList[a];
        // Both CSR segments are ordered by cell. Their summed offsets delimit
        // disjoint kick ranges, including newly injected and wall-bound slots.
        if (directory == PackingKickDirectory::scan)
            s.packingCellBegin[c] = atomicAdd(s.packingDirectorySize, s.packingCellCount[c]);
        else
        {
            s.packingCellBegin[c] = s.cellParticleOffset[c]
                + (directory == PackingKickDirectory::split ? s.preBaseCellOffset[c] : 0);
            atomicAdd(s.packingWorkCounts + 3, packingKickRange(s, c, directory));
        }
        s.packingCellCount[c] = 0;
    }
    grid.sync();

    __shared__ GpuReal partials[packingSectionNodes*32];
    if (directory == PackingKickDirectory::scan)
    {
        for (int i = globalThread; i < nParticles; i += globalStride)
        {
            const int c = s.pCellId[i];
            PackingParcelKick<GpuReal> kick{};
            if (c >= 0 && c < s.nCells && s.mobilePackingCorrectionCellMask[c]
                && packingKick(s, i, c, dt, kick))
                s.packingParcelKicks[s.packingCellBegin[c] + atomicAdd(&s.packingCellCount[c], 1)] = kick;
        }
        grid.sync();
        for (int a = globalThread; a < correctionCount; a += globalStride)
            atomicAdd(s.packingWorkCounts + 3, s.packingCellCount[s.mobilePackingCorrectionCellList[a]]);
        grid.sync();
        appendPackingCellTiles(s, correctionCount, directory, globalThread, globalStride);
    }
    else
    {
        const bool split = directory == PackingKickDirectory::split;
        appendPackingCellTiles(s, correctionCount, directory, globalThread, globalStride);
        grid.sync();
        if (globalThread == 0) s.packingWorkCounts[3] = 0;
        for (int t = blockIdx.x; t < s.packingWorkCounts[0]; t += gridDim.x)
        {
            const PackingTileTask task = s.packingTasks[t];
            const int c = task.workIndex, begin = s.packingCellBegin[c];
            for (int base = task.range.begin; base < task.range.end; base += blockDim.x)
            {
                const int k = base + threadIdx.x;
                bool kept = false;
                PackingParcelKick<GpuReal> kick{};
                if (k < task.range.end)
                {
                    const int i = mixtureParticles::parcel(s, c, k - begin, true, split);
                    kept = i >= 0 && i < nParticles && s.pCellId[i] == c && packingKick(s, i, c, dt, kick);
                }
                const unsigned active = __ballot_sync(0xffffffffu, kept);
                if (kept)
                {
                    const int slot = reservePackingWarpSlot(&s.packingCellCount[c], active);
                    s.packingParcelKicks[begin + slot] = kick;
                }
            }
        }
    }
    grid.sync();

    const int faceBase = s.packingTaskCapacity - s.packingSectionCapacity;
    const bool retile = directory != PackingKickDirectory::scan;
    if (globalThread == 0)
    {
        s.packingWorkCounts[2] = faceBase;
        if (retile) s.packingWorkCounts[0] = 0;
    }
    for (int a = globalThread/warpSize; a < correctionCount; a += globalStride/warpSize)
    {
        const int c = s.mobilePackingCorrectionCellList[a];
        if (s.packingCellCount[c] == 0) continue;
        if (retile && threadIdx.x%warpSize == 0) atomicAdd(s.packingWorkCounts + 3, s.packingCellCount[c]);
        const int begin = s.cellPlaneStart[c];
        for (int j = int(threadIdx.x)%warpSize; j < s.cellPlaneCount[c]; j+=warpSize)
        {
            const int face = s.cellFaceId[begin + j];
            const GpuReal flux = s.solidPressurePhiMomX[face];
            if (flux == 0) continue;
            const int owner = s.faceOwner[face];
            if (owner != c && s.mobilePackingCorrectionCellMask[owner]
                && s.packingCellCount[owner] > 0) continue;
            const int slot = atomicAdd(s.packingWorkCounts + 1, 1);
            if (slot >= s.nFaces) asm("trap;");
            const int other = owner == c ? s.faceNeighbour[face] : owner;
            const int otherPlane = packingCellPlane(s, other, face);
            atomicAdd(s.packingWorkCounts + 4,
                s.packingCellCount[c] + packingSideRange(s, other, otherPlane));
            s.packingFaceWork[slot] = {face, 0, 0, 0,
                static_cast<GpuReal>(fabs(flux)*dt*s.rhoSolid), GPU_R(0.0), GPU_R(1.0)};
        }
    }
    grid.sync();

    if (retile)
        appendPackingCellTiles(s, correctionCount, PackingKickDirectory::scan, globalThread, globalStride);
    const int faceCount = s.packingWorkCounts[1];
    {
        const int sections=s.packingSectionCapacity-2*faceCount;
        if (sections<=0 || s.packingWorkCounts[4]<0) asm("trap;");
        const int minTile=hardwareReductionTile(s.packingWorkCounts[4],blockDim.x,sections,1);
        for (int q = globalThread/warpSize; q < faceCount; q += globalStride/warpSize)
        {
            PackingFaceWork<GpuReal>& w = s.packingFaceWork[q];
            const int owner = s.faceOwner[w.face], neighbour = s.faceNeighbour[w.face];
            const int p0 = packingCellPlane(s, owner, w.face);
            const int p1 = packingCellPlane(s, neighbour, w.face);
            const int count0 = packingSideRange(s, owner, p0);
            const int count1 = packingSideRange(s, neighbour, p1);
            const int tile=max(minTile,packingGridTile(count0+count1));
            const int tiles0 = reductionTileCount(count0, tile);
            const int tasks = tiles0 + reductionTileCount(count1, tile);
            const int first = reservePackingWarpTasks(s, s.packingWorkCounts + 2, tasks);
            if (tasks > s.packingSectionCapacity - (first - faceBase)) asm("trap;");
            if (threadIdx.x%warpSize == 0)
            {
                w.taskCount = tasks;
                w.taskBegin = first;
            }
            if (count0 > 0)
                writePackingWarpTiles(s, first, q, p0, s.packingCellBegin[owner], count0, tile);
            if (count1 > 0)
                writePackingWarpTiles(s, first + tiles0, q, ~p1, s.packingCellBegin[neighbour], count1, tile);
        }
    }
    grid.sync();

    const int cellTaskEnd = faceBase;
    const int faceTaskEnd = s.packingWorkCounts[2];
    for (int t = cellTaskEnd + blockIdx.x; t < faceTaskEnd; t += gridDim.x)
    {
        const PackingTileTask task = s.packingTasks[t];
        const PackingFaceWork<GpuReal> w = s.packingFaceWork[task.workIndex];
        bool weighted;
        const GpuReal mass = packingTileUnitMass(s, task, w.face, dt, w.budget, partials, weighted);
        if (threadIdx.x == 0)
        {
            packingSectionSlot(s, t, cellTaskEnd)[0] = mass;
            s.packingTaskFlag[t] = weighted ? 1 : 0;
        }
    }
    grid.sync();
    for (int q = blockIdx.x; q < faceCount; q += gridDim.x)
    {
        const PackingFaceWork<GpuReal> w = s.packingFaceWork[q];
        GpuReal mass[1];
        bool weighted;
        packingFoldSections(s, w, cellTaskEnd, partials, mass, weighted);
        if (threadIdx.x == 0)
        {
            PackingFaceWork<GpuReal>& out = s.packingFaceWork[q];
            out.flags = weighted ? 1 : 0;
            if (mass[0] <= w.budget) out.lower = out.upper = GPU_R(1.0);
            else atomicAdd(s.packingWorkCounts + 6, 1);
        }
    }
    grid.sync();

    constexpr int digits = sizeof(GpuReal)==sizeof(float) ? FLT_MANT_DIG : DBL_MANT_DIG;
    for (int round = 0, first = 1; first <= digits; ++round, first += packingSectionBits)
    {
        int* const active = s.packingWorkCounts + 5 + ((round + 1) & 1);
        int* const next = s.packingWorkCounts + 5 + (round & 1);
        if (*active == 0) break;
        if (globalThread == 0) *next = 0;
        for (int t = cellTaskEnd + blockIdx.x; t < faceTaskEnd; t += gridDim.x)
        {
            if (s.packingTaskFlag[t] & 2) continue;
            const PackingTileTask task = s.packingTasks[t];
            const PackingFaceWork<GpuReal> w = s.packingFaceWork[task.workIndex];
            const GpuReal trial = w.lower + GPU_R(0.5)*(w.upper - w.lower);
            if (!(trial > w.lower && trial < w.upper)) continue;
            GpuReal mass[packingSectionNodes];
            bool constant;
            packingTileSectionMass(s, task, w.face, dt, w.lower, w.upper, partials, mass, constant);
            if (threadIdx.x == 0)
            {
                GpuReal* slot = packingSectionSlot(s, t, cellTaskEnd);
                #pragma unroll
                for (int j = 0; j < packingSectionNodes; ++j) slot[j] = mass[j];
                if (constant) s.packingTaskFlag[t] |= 2;
            }
        }
        grid.sync();
        for (int q = blockIdx.x; q < faceCount; q += gridDim.x)
        {
            const PackingFaceWork<GpuReal> w = s.packingFaceWork[q];
            const GpuReal trial = w.lower + GPU_R(0.5)*(w.upper - w.lower);
            if (!(trial > w.lower && trial < w.upper)) continue;
            GpuReal mass[packingSectionNodes];
            bool weighted;
            packingFoldSections(s, w, cellTaskEnd, partials, mass, weighted);
            if (threadIdx.x == 0)
            {
                PackingFaceWork<GpuReal>& out = s.packingFaceWork[q];
                int low = 0, high = packingSectionNodes + 1;
                bool open = true;
                for (int iteration = first; open && iteration < first + packingSectionBits; ++iteration)
                {
                    const GpuReal step = out.lower + GPU_R(0.5)*(out.upper - out.lower);
                    const int node = (low + high)/2;
                    if (packingTrialOver(mass[node - 1], w.budget, w.flags & 1)) { out.upper = step; high = node; }
                    else { out.lower = step; low = node; }
                    const GpuReal following = out.lower + GPU_R(0.5)*(out.upper - out.lower);
                    open = iteration < digits && following > out.lower && following < out.upper;
                }
                if (open) atomicAdd(next, 1);
            }
        }
        grid.sync();
    }
    for (int q = globalThread; q < faceCount; q += globalStride)
        s.packingFaceResponse[s.packingFaceWork[q].face] = s.packingFaceWork[q].lower;
    grid.sync();

    for (int t = blockIdx.x; t < s.packingWorkCounts[0]; t += gridDim.x)
    {
        const PackingTileTask task = s.packingTasks[t];
        const int c=task.workIndex;
        const int end=min(task.range.end,s.packingCellBegin[c]+s.packingCellCount[c]);
        const int lane=threadIdx.x%warpSize;
        for (int start=task.range.begin+int(threadIdx.x)-lane;start<end;start+=blockDim.x)
        {
            const int k=start+lane;
            bool defer=false;
            if (k<end)
            {
                const auto kick=s.packingParcelKicks[k];
                if (kick.particle>=0) defer=applyMobilePackingCorrectionToParticleDevice(s,kick,dt,k,PackingGainSearch::lane);
            }
            unsigned pending=__ballot_sync(0xffffffffu,defer);
            while (pending)
            {
                const int slot=start+__ffs(pending)-1;
                const auto kick=s.packingParcelKicks[slot];
                if (applyMobilePackingCorrectionToParticleDevice(s,kick,dt,slot,PackingGainSearch::warp))
                {
                    // The tile flags are dead after the face folds. Overflow
                    // stays on the warp and completes the same exact search.
                    int q=lane==0 ? atomicAdd(s.packingWorkCounts+7,1) : 0;
                    q=__shfl_sync(0xffffffffu,q,0);
                    if (q<s.packingTaskCapacity)
                    {
                        if (lane==0) s.packingTaskFlag[q]=slot;
                    }
                    else applyMobilePackingCorrectionToParticleDevice(s,kick,dt,slot,PackingGainSearch::finishWarp);
                }
                pending&=pending-1;
            }
        }
    }
    grid.sync();
    const int count=min(s.packingWorkCounts[7],s.packingTaskCapacity);
    for (int q=0;q<count;++q)
    {
        const int slot=s.packingTaskFlag[q];
        const auto kick=s.packingParcelKicks[slot];
        applyMobilePackingCorrectionToParticleDevice(s,kick,dt,slot,PackingGainSearch::grid);
    }
}

#endif

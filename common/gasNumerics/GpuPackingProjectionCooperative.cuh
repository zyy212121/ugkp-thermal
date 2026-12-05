#include "GpuPrecisionTypes.H"
#ifndef UGKWP_GPU_PACKING_PROJECTION_COOPERATIVE_CUH
#define UGKWP_GPU_PACKING_PROJECTION_COOPERATIVE_CUH

#include <cooperative_groups.h>
#include "../gasTransport/MixtureParticleDirectory.cuh"
#include "../GpuPackingMassGrid.cuh"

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

__device__ void applyMobilePackingCorrectionToParticleDevice
(
    DeviceState& s, const PackingParcelKick<GpuReal>& kick, const GpuTime dt
)
{
    if (kick.dx == 0 && kick.dy == 0 && kick.dz == 0) return;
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
    gain = packingRealizedParcelGain(s,kick,c,dt,gain);
    if (!(gain > 0)) return;
    invalidatePackingPrediction(s,i,c);
    const GpuReal dux = gain*kick.dx;
    const GpuReal duy = gain*kick.dy;
    const GpuReal duz = gain*kick.dz;
    s.pux[i] = finiteOr(s.pux[i], GPU_R(0.0)) + dux;
    s.puy[i] = finiteOr(s.puy[i], GPU_R(0.0)) + duy;
    s.puz[i] = finiteOr(s.puz[i], GPU_R(0.0)) + duz;
    s.puxOld[i] = finiteOr(s.puxOld[i], GPU_R(0.0)) + dux;
    s.puyOld[i] = finiteOr(s.puyOld[i], GPU_R(0.0)) + duy;
    s.puzOld[i] = finiteOr(s.puzOld[i], GPU_R(0.0)) + duz;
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
    int* flags = s.packingDirectorySize;
    for (int i = thread; i < seeds; i += stride)
    {
        const int c = s.mobilePackingActiveCellList[i];
        const auto row = packingJacobiRow(s, c, s.mobilePackingActiveCellMask);
        if (!isfinite(row.diagonal) || row.neighbourSum != 0)
        {
            atomicExch(flags, 1);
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

__device__ __forceinline__ void collectPackingKick
(
    DeviceState& s, const int i, const int c, const GpuTime dt
)
{
    if (!mobilePackingParticleEligible(s, i)) return;
    PackingParcelKick<GpuReal> kick{i};
    mobilePackingParticleVelocityCorrection(s, i, kick.dx, kick.dy, kick.dz);
    if (!packingMayChangeCrossing(s, kick, c, dt)) return;
    const int slot = s.packingCellBegin[c] + atomicAdd(&s.packingCellCount[c], 1);
    s.packingParcelKicks[slot] = kick;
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
    for (int iter = 0; iter < coupledSweeps; ++iter)
    {
        const bool expand = iter + 1 < s.packingProjectionIterations;
        const int slotOffset = pressureActiveCount - previousTotal;
        for (int i = globalThread; i < pressureActiveCount; i += globalStride)
        {
            const int c = s.mobilePackingActiveCellList[i];
            const GpuReal value = mobilePackingProjectedJacobiValue(s, c, oldPressure);
            newPressure[c] = value;
            // Discover neighbours for the next sweep while evaluating this
            // row. Its new entries start past the current immutable prefix.
            if (expand && value > 0 && oldPressure[c] == 0)
                addMobilePackingNeighbours(s, c, s.mobilePackingActiveCellList,
                    appendCount, s.mobilePackingActiveCellMask, slotOffset);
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
            s.packingCellBegin[c] = s.cellParticleOffset[c]
                + (directory == PackingKickDirectory::split ? s.preBaseCellOffset[c] : 0);
        s.packingCellCount[c] = 0;
    }
    grid.sync();

    // Spread the blocks over the cell lists and divide each cell's faces
    // and particles among its blocks. A face without a candidate on either
    // side retains the unit gain written during flux reconstruction.
    const int blocks = static_cast<int>(gridDim.x);
    const int groups = min(correctionCount, blocks);
    const int group = blockIdx.x % groups;
    const int rank = blockIdx.x / groups;
    const int groupSize = 1 + (blocks - 1 - group)/groups;
    if (directory == PackingKickDirectory::scan)
    {
        for (int i = globalThread; i < nParticles; i += globalStride)
        {
            const int c = s.pCellId[i];
            if (c >= 0 && c < s.nCells && s.mobilePackingCorrectionCellMask[c])
                collectPackingKick(s, i, c, dt);
        }
    }
    else
    {
        const bool split = directory == PackingKickDirectory::split;
        for (int a = group; a < correctionCount; a += groups)
        {
            const int c = s.mobilePackingCorrectionCellList[a];
            const int count = mixtureParticles::count(s, c, true, split);
            for (int k = rank*blockDim.x + threadIdx.x; k < count; k += groupSize*blockDim.x)
            {
                const int i = mixtureParticles::parcel(s, c, k, true, split);
                if (i >= 0 && i < nParticles && s.pCellId[i] == c)
                    collectPackingKick(s, i, c, dt);
            }
        }
    }
    grid.sync();
    for (int a = group; a < correctionCount; a += groups)
    {
        const int c = s.mobilePackingCorrectionCellList[a];
        if (s.packingCellCount[c] == 0) continue;
        const int begin = s.cellPlaneStart[c];
        for (int j = rank; j < s.cellPlaneCount[c]; j += groupSize)
        {
            const int face = s.cellFaceId[begin + j];
            if (s.solidPressurePhiMomX[face] == 0) continue;
            const int owner = s.faceOwner[face];
            if (owner != c && s.mobilePackingCorrectionCellMask[owner]
                && s.packingCellCount[owner] > 0) continue;
            const GpuReal gain = packingFaceGain(s, face, dt);
            if (threadIdx.x == 0) s.packingFaceResponse[face] = gain;
        }
    }
    grid.sync();
    for (int a = group; a < correctionCount; a += groups)
    {
        const int c = s.mobilePackingCorrectionCellList[a];
        const int begin = s.packingCellBegin[c], count = s.packingCellCount[c];
        for (int k = rank*blockDim.x + threadIdx.x; k < count; k += groupSize*blockDim.x)
            applyMobilePackingCorrectionToParticleDevice(s, s.packingParcelKicks[begin + k], dt);
    }
}

#endif

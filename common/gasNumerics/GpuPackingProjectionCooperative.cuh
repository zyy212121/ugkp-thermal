#include "GpuPrecisionTypes.H"
#ifndef UGKWP_GPU_PACKING_PROJECTION_COOPERATIVE_CUH
#define UGKWP_GPU_PACKING_PROJECTION_COOPERATIVE_CUH

#include <cooperative_groups.h>

namespace packingCg = cooperative_groups;

__device__ void expandMobilePackingActivityFrontierDevice
(
    DeviceState& s,
    const int frontierI,
    const int* frontier,
    int* nextFrontier,
    int* nextFrontierCount,
    int* accumulatedCells,
    int* accumulatedCount,
    int* activityMask
)
{
    const int c = frontier[frontierI];
    if (c < 0 || c >= s.nCells)
    {
        return;
    }
    const int start = s.cellPlaneStart[c];
    const int nCellFaces = s.cellPlaneCount[c];
    for (int j = 0; j < nCellFaces; ++j)
    {
        const int f = s.cellFaceId[start + j];
        if (f < 0 || f >= s.nFaces)
        {
            continue;
        }
        const int own = s.faceOwner[f];
        const int nei = s.faceNeighbour[f];
        if (nei < 0 || nei >= s.nCells)
        {
            continue;
        }
        const int other = own == c ? nei : own;
        if (other < 0 || other >= s.nCells)
        {
            continue;
        }
        if (atomicCAS(&activityMask[other], 0, 1) != 0)
        {
            continue;
        }
        const int nextSlot = atomicAdd(nextFrontierCount, 1);
        const int accumulatedSlot = atomicAdd(accumulatedCount, 1);
        if (nextSlot < s.nCells)
        {
            nextFrontier[nextSlot] = other;
        }
        if (accumulatedSlot < s.nCells)
        {
            accumulatedCells[accumulatedSlot] = other;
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

__device__ void solveActiveMobilePackingPressureJacobiDevice
(
    DeviceState& s,
    const int activeI,
    const int* activeCells,
    const GpuReal* oldPressure,
    GpuReal* newPressure
)
{
    const int c = activeCells[activeI];
    newPressure[c] = mobilePackingProjectedJacobiValue(s, c, oldPressure);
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

__global__ void completeMobilePackingProjectionCooperativeKernel
(
    DeviceState* sp,
    const GpuTime requestedDt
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

    int* currentFrontier = s.mobilePackingFrontierCurrent;
    int* nextFrontier = s.mobilePackingFrontierNext;
    int* currentFrontierCount = s.mobilePackingFrontierCurrentCount;
    int* nextFrontierCount = s.mobilePackingFrontierNextCount;
    for (int layer = 0; layer < s.packingProjectionIterations; ++layer)
    {
        if (globalThread == 0)
        {
            *nextFrontierCount = 0;
        }
        grid.sync();
        const int frontierCount =
            checkedMobilePackingCount(s, currentFrontierCount);
        for
        (
            int frontierI = globalThread;
            frontierI < frontierCount;
            frontierI += globalStride
        )
        {
            expandMobilePackingActivityFrontierDevice
            (
                s,
                frontierI,
                currentFrontier,
                nextFrontier,
                nextFrontierCount,
                s.mobilePackingActiveCellList,
                s.mobilePackingActiveCellCount,
                s.mobilePackingActiveCellMask
            );
        }
        grid.sync();
        int* frontierSwap = currentFrontier;
        currentFrontier = nextFrontier;
        nextFrontier = frontierSwap;
        int* countSwap = currentFrontierCount;
        currentFrontierCount = nextFrontierCount;
        nextFrontierCount = countSwap;
    }

    GpuReal* oldPressure = s.collisionalPressure;
    GpuReal* newPressure = s.pressureKickScale;
    for (int iter = 0; iter < s.packingProjectionIterations; ++iter)
    {
        const int activeCount =
            checkedMobilePackingCount(s, s.mobilePackingActiveCellCount);
        for
        (
            int activeI = globalThread;
            activeI < activeCount;
            activeI += globalStride
        )
        {
            solveActiveMobilePackingPressureJacobiDevice
            (
                s,
                activeI,
                s.mobilePackingActiveCellList,
                oldPressure,
                newPressure
            );
        }
        grid.sync();
        GpuReal* pressureSwap = oldPressure;
        oldPressure = newPressure;
        newPressure = pressureSwap;
    }

    const int pressureActiveCount =
        checkedMobilePackingCount(s, s.mobilePackingActiveCellCount);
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
        *s.mobilePackingFrontierNextCount = 0;
    }
    grid.sync();
    for
    (
        int activeI = globalThread;
        activeI < pressureActiveCount;
        activeI += globalStride
    )
    {
        expandMobilePackingActivityFrontierDevice
        (
            s,
            activeI,
            s.mobilePackingActiveCellList,
            s.mobilePackingFrontierNext,
            s.mobilePackingFrontierNextCount,
            s.mobilePackingCorrectionCellList,
            s.mobilePackingCorrectionCellCount,
            s.mobilePackingCorrectionCellMask
        );
    }
    grid.sync();

    for
    (
        int f = globalThread;
        f < s.nFaces;
        f += globalStride
    )
    {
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
    // Cell reservations bound the number of eligible parcels. Only kicks
    // that can change a signed face transfer enter the dense part of each
    // cell reservation. Empty slots keep a sentinel for grid-wide publishing.
    for (int i = globalThread; i < nParticles; i += globalStride)
        s.packingParcelKicks[i].particle = -1;
    for (int a = globalThread; a < correctionCount; a += globalStride)
    {
        const int c = s.mobilePackingCorrectionCellList[a];
        s.packingCellBegin[c] = atomicAdd(s.packingDirectorySize, s.packingCellCount[c]);
        s.packingCellCount[c] = 0;
    }
    grid.sync();

    for (int i = globalThread; i < nParticles; i += globalStride)
    {
        if (!mobilePackingParticleEligible(s, i)) continue;
        const int c = s.pCellId[i];
        if (c < 0 || c >= s.nCells || !s.mobilePackingCorrectionCellMask[c]) continue;
        PackingParcelKick<GpuReal> kick{i};
        mobilePackingParticleVelocityCorrection(s, i, kick.dx, kick.dy, kick.dz);
        if (!packingMayChangeCrossing(s, kick, c, dt)) continue;
        const int slot = s.packingCellBegin[c] + atomicAdd(&s.packingCellCount[c], 1);
        s.packingParcelKicks[slot] = kick;
    }
    grid.sync();
    for (int face = blockIdx.x; face < s.nFaces; face += gridDim.x)
    {
        const GpuReal gain = packingFaceGain(s, face, dt);
        if (threadIdx.x == 0) s.packingFaceResponse[face] = gain;
    }
    grid.sync();
    const int directorySize = *s.packingDirectorySize;
    for (int k = globalThread; k < directorySize; k += globalStride)
    {
        const auto& kick = s.packingParcelKicks[k];
        if (kick.particle >= 0) applyMobilePackingCorrectionToParticleDevice(s, kick, dt);
    }
}

#endif

#include "GpuPrecisionTypes.H"
#ifndef UGKWP_GPU_PACKING_PROJECTION_ALGEBRA_CUH
#define UGKWP_GPU_PACKING_PROJECTION_ALGEBRA_CUH

__device__ GpuReal packingResponseFraction
(
    const DeviceState& s,
    const int own,
    const int nei,
    const GpuReal w
)
{
    const GpuReal rhoMobileOwn =
        clampMin(finiteOr(s.mobilePackingRho[own], GPU_R(0.0)), GPU_R(0.0));
    const GpuReal rhoTotalOwn =
        clampMin
        (
            finiteOr(s.mobilePackingRho[own], GPU_R(0.0))
          + finiteOr(s.packingStuckRho[own], GPU_R(0.0)),
            GPU_R(0.0)
        );
    GpuReal rhoMobile = rhoMobileOwn;
    GpuReal rhoTotal = rhoTotalOwn;
    if (nei >= 0 && nei < s.nCells)
    {
        const GpuReal rhoMobileNei =
            clampMin(finiteOr(s.mobilePackingRho[nei], GPU_R(0.0)), GPU_R(0.0));
        const GpuReal rhoTotalNei =
            clampMin
            (
                finiteOr(s.mobilePackingRho[nei], GPU_R(0.0))
              + finiteOr(s.packingStuckRho[nei], GPU_R(0.0)),
                GPU_R(0.0)
            );
        rhoMobile = w*rhoMobileOwn + (GPU_R(1.0) - w)*rhoMobileNei;
        rhoTotal = w*rhoTotalOwn + (GPU_R(1.0) - w)*rhoTotalNei;
    }
    const GpuReal minimumRho = s.epsSMin*s.rhoSolid;
    if (rhoTotal <= minimumRho)
    {
        return GPU_R(0.0);
    }
    return clampRange(rhoMobile/rhoTotal, GPU_R(0.0), GPU_R(1.0));
}

struct PackingJacobiRow
{
    GpuReal diagonal, neighbourSum;
};

struct PackingJacobiEntry
{
    int peer;
    GpuReal weight,diagonalFactor;
};

__device__ __forceinline__ PackingJacobiEntry packingJacobiEntry
(const DeviceState& s,int c,int plane)
{
    const int f=s.cellFaceId[plane];
    if (f<0 || f>=s.nFaces) return {-1,0,0};
    const int own=s.faceOwner[f],nei=s.faceNeighbour[f];
    const GpuReal geometry=clampMin(finiteOr(s.magSf[f]*s.deltaCoeffs[f],GPU_R(0.0)),GPU_R(0.0));
    if (nei>=0 && nei<s.nCells)
    {
        const GpuReal w=clampRange(finiteOr(s.faceWeight[f],GPU_R(0.5)),GPU_R(0.0),GPU_R(1.0));
        return {own==c ? nei : own,geometry*packingResponseFraction(s,own,nei,w),GPU_R(1.0)};
    }
    if (own==c && s.gasBoundaryKind[f]==0)
        return {-1,geometry,packingResponseFraction(s,own,-1,GPU_R(1.0))};
    return {-1,0,0};
}

template<class Value>
__device__ PackingJacobiRow packingJacobiRow
(const DeviceState& s,int c,const Value* pressure)
{
    GpuReal diagonal=0,neighbourSum=0;
    const int start=s.cellPlaneStart[c],end=start+s.cellPlaneCount[c];
    for (int j=start;j<end;++j)
    {
        const auto e=packingJacobiEntry(s,c,j);
        diagonal+=e.weight*e.diagonalFactor;
        if (e.peer>=0)
            neighbourSum+=e.weight*clampMin(finiteOr(GpuReal(pressure[e.peer]),GPU_R(0.0)),GPU_R(0.0));
    }
    return {diagonal,neighbourSum};
}

__device__ GpuReal packingProjectionRhs(const DeviceState& s, int c)
{
    return clampRange
    (
        finiteOr(s.pressureDeltaEnergy[c], GPU_R(0.0)),
        -OfGreat,
        OfGreat
    );
}

__device__ GpuReal relaxPackingJacobiValue(GpuReal previous, GpuReal candidate)
{
    const GpuReal relaxed =
        (GPU_R(1.0) - mobilePackingJacobiOmega)
       *clampMin(finiteOr(previous, GPU_R(0.0)), GPU_R(0.0))
      + mobilePackingJacobiOmega*candidate;
    return clampRange(finiteOr(relaxed, GPU_R(0.0)), GPU_R(0.0), OfGreat);
}

__device__ GpuReal packingJacobiCandidate(GpuReal rhs, const PackingJacobiRow& row)
{
    return clampMin((rhs + row.neighbourSum)/row.diagonal, GPU_R(0.0));
}

__device__ GpuReal mobilePackingProjectedJacobiValue
(
    const DeviceState& s, int c, const GpuReal* oldPressure
)
{
    const auto row = packingJacobiRow(s, c, oldPressure);
    if (row.diagonal <= OfVSmall) return GPU_R(0.0);
    return relaxPackingJacobiValue(oldPressure[c], packingJacobiCandidate(packingProjectionRhs(s, c), row));
}

// The active prefix is immutable. Each warp holds one row across the
// coupled sweeps and folds in the original face order, including boundaries.
struct PackingWarpRow
{
    int cell=-1,lanes=0,peer=-1;
    GpuReal weight=0,diagonal=0,rhs=0;

    __device__ __forceinline__ GpuReal advance
    (const DeviceState& s,int index,int lane,const GpuReal* pressure)
    {
        if (cell<0)
        {
            cell=s.mobilePackingActiveCellList[index];
            lanes=s.cellPlaneCount[cell];
            if (lanes<=warpSize)
            {
                PackingJacobiEntry e{-1,0,0};
                if (lane<lanes) e=packingJacobiEntry(s,cell,s.cellPlaneStart[cell]+lane);
                peer=e.peer;
                weight=peer>=0 ? e.weight : 0;
                rhs=packingProjectionRhs(s,cell);
                for (int j=0;j<lanes;++j)
                    diagonal+=__shfl_sync(0xffffffffu,e.weight,j)*__shfl_sync(0xffffffffu,e.diagonalFactor,j);
            }
        }
        if (lanes>warpSize)
            return lane==0 ? mobilePackingProjectedJacobiValue(s,cell,pressure) : GpuReal(0);
        if (diagonal<=OfVSmall) return GpuReal(0);
        const GpuReal v=peer>=0 ? clampMin(finiteOr(pressure[peer],GPU_R(0.0)),GPU_R(0.0)) : GpuReal(0);
        GpuReal sum=0;
        for (int j=0;j<lanes;++j)
            sum+=__shfl_sync(0xffffffffu,weight,j)*__shfl_sync(0xffffffffu,v,j);
        return relaxPackingJacobiValue(pressure[cell],packingJacobiCandidate(rhs,{diagonal,sum}));
    }
};

__device__ void mobilePackingParticleVelocityCorrection
(
    const DeviceState& s,
    const int particleI,
    GpuReal& dux,
    GpuReal& duy,
    GpuReal& duz
)
{
    const int c = s.pCellId[particleI];
    dux = finiteOr(s.pressureDeltaMomX[c], GPU_R(0.0));
    duy = finiteOr(s.pressureDeltaMomY[c], GPU_R(0.0));
    duz = finiteOr(s.pressureDeltaMomZ[c], GPU_R(0.0));

    int closestPlane = -1;
    GpuReal closestCoordinate = GPU_R(1.0);
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    for (int j = 0; j < count; ++j)
    {
        const int plane = start + j;
        const GpuReal nx = s.planeNx[plane];
        const GpuReal ny = s.planeNy[plane];
        const GpuReal nz = s.planeNz[plane];
        const GpuReal centreToFaceDistance =
            s.planeD[plane]
          - (nx*s.Cx[c] + ny*s.Cy[c] + nz*s.Cz[c]);
        if (!(centreToFaceDistance > OfVSmall))
        {
            continue;
        }
        const GpuReal particleToFaceDistance =
            s.planeD[plane]
          - (nx*s.px[particleI] + ny*s.py[particleI] + nz*s.pz[particleI]);
        const GpuReal coordinate = clampRange
        (
            finiteOr(particleToFaceDistance/centreToFaceDistance, GPU_R(1.0)),
            GPU_R(0.0),
            GPU_R(1.0)
        );
        if (coordinate < closestCoordinate)
        {
            closestCoordinate = coordinate;
            closestPlane = plane;
        }
    }
    if (closestPlane < 0)
    {
        return;
    }

    const int faceI = s.cellFaceId[closestPlane];
    if (faceI < 0 || faceI >= s.nFaces)
    {
        return;
    }
    const GpuReal magSf = clampMin(finiteOr(s.magSf[faceI], GPU_R(0.0)), GPU_R(0.0));
    if (magSf <= OfVSmall)
    {
        return;
    }
    const GpuReal nx = s.planeNx[closestPlane];
    const GpuReal ny = s.planeNy[closestPlane];
    const GpuReal nz = s.planeNz[closestPlane];
    const GpuReal sign = s.faceOwner[faceI] == c ? GPU_R(1.0) : -GPU_R(1.0);
    const GpuReal faceVelocityCorrection =
        sign*finiteOr(s.solidPressurePhiEnergy[faceI], GPU_R(0.0))/magSf;
    const GpuReal cellNormalCorrection = dux*nx + duy*ny + duz*nz;
    const GpuReal faceBlend = GPU_R(1.0) - closestCoordinate;
    const GpuReal normalAdjustment =
        faceBlend*(faceVelocityCorrection - cellNormalCorrection);
    dux += normalAdjustment*nx;
    duy += normalAdjustment*ny;
    duz += normalAdjustment*nz;
}

#endif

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

__device__ bool packingEndpointOutside
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick, int plane,
    GpuTime dt, GpuReal gain, GPU_OPERATOR_GEOMETRY tolerance
)
{
    const int i = kick.particle;
    // Match both rounded velocity stores and the midpoint in the tracker.
    const GpuReal dx = gain*kick.dx, dy = gain*kick.dy, dz = gain*kick.dz;
    const auto vx = GPU_OPERATOR_G(0.5)*((s.puxOld[i]+dx)+(s.pux[i]+dx));
    const auto vy = GPU_OPERATOR_G(0.5)*((s.puyOld[i]+dy)+(s.puy[i]+dy));
    const auto vz = GPU_OPERATOR_G(0.5)*((s.puzOld[i]+dz)+(s.puz[i]+dz));
    return facePlaneDistance(s, plane, s.px[i]+dt*vx, s.py[i]+dt*vy, s.pz[i]+dt*vz)
        > tolerance;
}

// A whole-parcel crossing is constant on intervals of the pressure gain.
// Only a change of crossing in the signed pressure direction transports the
// requested volume. Resolve the lower edge of each accepted transfer interval.
__device__ GpuReal packingRealizedParcelGain
(
    const DeviceState& s, const PackingParcelKick<GpuReal>& kick,
    const int cell, const GpuTime dt, const GpuReal maximum
)
{
    if (!(maximum > 0)) return GPU_R(0.0);
    const int begin = s.cellPlaneStart[cell];
    const int count = s.cellPlaneCount[cell];
    const auto tolerance = cellClassificationTolerance(s, cell);
    constexpr int digits = sizeof(GpuReal) == sizeof(float) ? FLT_MANT_DIG : DBL_MANT_DIG;
    GpuReal required = GPU_R(0.0);
    for (int j = 0; j < count; ++j)
    {
        const int plane = begin+j;
        const int face = s.cellFaceId[plane];
        const auto flux = s.solidPressurePhiMomX[face];
        if (flux == 0) continue;
        const bool outward = (flux > 0) == (s.faceOwner[face] == cell);
        if (packingEndpointOutside(s,kick,plane,dt,0,tolerance) == outward
         || packingEndpointOutside(s,kick,plane,dt,maximum,tolerance) != outward
         || packingEndpointOutside(s,kick,plane,dt,required,tolerance) == outward)
            continue;

        GpuReal low = required, high = maximum;
        for (int bit = 0; bit <= digits; ++bit)
        {
            const GpuReal middle = low + GPU_R(0.5)*(high-low);
            if (!(middle > low && middle < high)) break;
            if (packingEndpointOutside(s,kick,plane,dt,middle,tolerance) == outward)
                high = middle;
            else
                low = middle;
        }
        required = high;
    }
    if (!(required > 0)) return GPU_R(0.0);
    // Recheck the published choice with the tracker's rounded endpoint. An
    // unbudgeted crossing, including a tangential change through another face,
    // cannot be bought with a pressure budget on this face.
    for (int j = 0; j < count; ++j)
    {
        const int plane = begin+j;
        const int face = s.cellFaceId[plane];
        const bool freeOutside = packingEndpointOutside(s,kick,plane,dt,0,tolerance);
        const bool outside = packingEndpointOutside(s,kick,plane,dt,required,tolerance);
        if (outside == freeOutside) continue;
        const auto flux = s.solidPressurePhiMomX[face];
        if (flux == 0 || outside != ((flux > 0) == (s.faceOwner[face] == cell))
         || outside != packingEndpointOutside(s,kick,plane,dt,maximum,tolerance))
            return GPU_R(0.0);
    }
    return required;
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

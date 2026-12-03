#pragma once
#include "GpuOperatorContract.cuh"
#include "GpuFaceGeometry.cuh"
#define GPU_GEOMETRY_LARGE GPU_OPERATOR_G(1.0e300)
__device__ bool pointInsideCell(const DeviceState& s, const int c, const GPU_OPERATOR_GEOMETRY x, const GPU_OPERATOR_GEOMETRY y, const GPU_OPERATOR_GEOMETRY z)
{
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    const GPU_OPERATOR_GEOMETRY tol = cellClassificationTolerance(s, c);
    for (int i = 0; i < count; ++i)
    {
        const int p = start + i;
        const GPU_OPERATOR_GEOMETRY dist =
            facePlaneDistance(s,p,x,y,z);
        if (dist > tol)
        {
            return false;
        }
    }
    return true;
}

__device__ int mostViolatedPlane
(
    const DeviceState& s,
    const int c,
    const GPU_OPERATOR_GEOMETRY x,
    const GPU_OPERATOR_GEOMETRY y,
    const GPU_OPERATOR_GEOMETRY z
)
{
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    int plane = -1;
    GPU_OPERATOR_GEOMETRY maxDist = -GPU_GEOMETRY_LARGE;
    for (int i = 0; i < count; ++i)
    {
        const int p = start + i;
        const GPU_OPERATOR_GEOMETRY dist =
            facePlaneDistance(s,p,x,y,z);
        if (dist > maxDist)
        {
            maxDist = dist;
            plane = p;
        }
    }
    return plane;
}

// Classify the endpoint and, on exit, select the first intersection using
// the same distances. Equal fractions retain the earlier plane in cell order.
__device__ bool segmentEndpointInside
(
    const DeviceState& s,
    const int c,
    const GPU_OPERATOR_GEOMETRY x0,
    const GPU_OPERATOR_GEOMETRY y0,
    const GPU_OPERATOR_GEOMETRY z0,
    const GPU_OPERATOR_GEOMETRY x1,
    const GPU_OPERATOR_GEOMETRY y1,
    const GPU_OPERATOR_GEOMETRY z1,
    int& plane,
    GPU_OPERATOR_GEOMETRY& hitT
)
{
    if(s.reception.donorBounds && s.reception.donorBounds[c].contains(x1,y1,z1))
    {
        plane=-1;hitT=GPU_OPERATOR_G(1.0);return true;
    }
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    const GPU_OPERATOR_GEOMETRY tol = cellClassificationTolerance(s, c);
    GPU_OPERATOR_GEOMETRY bestT = GPU_OPERATOR_G(2.0);
    bool outside = false;
    plane = -1;
    for (int i = 0; i < count; ++i)
    {
        const int p = start + i;
        const GPU_OPERATOR_GEOMETRY d1 = facePlaneDistance(s, p, x1, y1, z1);
        if (d1 <= tol) continue;
        // Both comparisons matter for unordered distances: classification uses
        // >, whereas the intersection loop historically skipped only <=.
        outside = outside || d1 > tol;
        const GPU_OPERATOR_GEOMETRY d0 = facePlaneDistance(s, p, x0, y0, z0);
        const GPU_OPERATOR_GEOMETRY denom = d1 - d0;
        GPU_OPERATOR_GEOMETRY fraction = GPU_OPERATOR_G(1.0);
        if (denom > GPU_OPERATOR_G(1.0e-300))
        {
            fraction = (tol - d0)/denom;
        }
        fraction = clampRange(fraction, GPU_OPERATOR_G(0.0), GPU_OPERATOR_G(1.0));
        if (fraction < bestT)
        {
            bestT = fraction;
            plane = p;
        }
    }
    hitT = bestT <= GPU_OPERATOR_G(1.0) ? bestT : GPU_OPERATOR_G(1.0);
    if (outside && plane < 0)
    {
        plane = mostViolatedPlane(s, c, x1, y1, z1);
    }
    return !outside;
}
#undef GPU_GEOMETRY_LARGE

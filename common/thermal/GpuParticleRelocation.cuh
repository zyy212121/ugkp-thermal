#pragma once

// A point inside every plane has no exit face. Once any participating lane
// sees an exit, finish each lane's search over its own remaining planes.
__device__ int relocationExitPlane
(
    const DeviceState& s, int cell,
    GPU_OPERATOR_GEOMETRY x, GPU_OPERATOR_GEOMETRY y, GPU_OPERATOR_GEOMETRY z
)
{
    const auto tolerance = cellClassificationTolerance(s, cell);
    const int begin = s.cellPlaneStart[cell];
    const int end = begin + s.cellPlaneCount[cell];
    for (int p = begin; p < end; ++p)
    {
        const auto distance = facePlaneDistance(s, p, x, y, z);
        const bool outside = distance > tolerance;
#ifdef __CUDA_ARCH__
        if (!__any_sync(__activemask(), outside)) continue;
#else
        if (!outside) continue;
#endif
        int plane = outside ? p : -1;
        auto largest = outside ? distance : tolerance;
        for (int next = p + 1; next < end; ++next)
        {
            const auto other = facePlaneDistance(s, next, x, y, z);
            if (other > largest)
            {
                largest = other;
                plane = next;
            }
        }
        return plane;
    }
    return -1;
}

__global__ void relocateMobileParticleCellsKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if (!ugkp::diagnostics::blockMayProceed(s.diagnostics)) return;
    const int count = *s.particleCountDevice;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < count; i += blockDim.x*gridDim.x)
    {
        if (!s.pStatus[i] || s.pStuck[i]) continue;
        int cell = s.pCellId[i];
        for (int hop = 0; hop < s.nCells && cell >= 0 && cell < s.nCells; ++hop)
        {
            const int plane = relocationExitPlane(s, cell, s.px[i], s.py[i], s.pz[i]);
            if (plane < 0 || s.cellFaceKind[plane] != 0) break;
            const int next = s.cellFaceNeighbor[plane];
            if (next < 0 || next == cell) break;
            cell = next;
        }
        s.pCellId[i] = cell;
    }
}

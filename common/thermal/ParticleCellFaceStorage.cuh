#pragma once

// Standalone mesh upload owns these arrays. A bound particle phase receives
// the same three addresses together in bindParticleGas.
template<class State>
int prepareParticleCellFaceUpload(State* state)
{
    if (state->cellPlaneStart || state->nCells == 0) return 0;
    const size_t n = static_cast<size_t>(state->nCells);
    const size_t planes = static_cast<size_t>(state->nCellPlanes);
    if (allocate(state->cellPlaneStart, n, "cudaMalloc strict cellPlaneStart") == 0
        && allocate(state->cellPlaneCount, n, "cudaMalloc strict cellPlaneCount") == 0
        && allocate(state->cellFaceId, planes, "cudaMalloc strict cellFaceId") == 0
        && syncDeviceState(state, "publish owned particle cell-face addressing") == 0)
        return 0;
    release(state->cellFaceId);
    release(state->cellPlaneCount);
    release(state->cellPlaneStart);
    return 1;
}

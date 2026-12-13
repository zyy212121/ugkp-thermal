#pragma once
#include "CsrPersistentQueue.cuh"
#include "CsrTaskParticle.cuh"

template<bool Compact>
struct PressureContactTileOperation
{
    CsrReductionTask* current;
    __device__ bool prepare(DeviceState& s, const int task)
    {
        *current = s.csrReductionTasks[task];
        return true;
    }
    __device__ void execute(DeviceState& s, const int task)
    {
        const CsrReductionTask t = *current;
        bool local = false;
        for (int pos = t.range.begin + threadIdx.x; pos < t.range.end; pos += blockDim.x)
        {
            const int i = csrTaskParticle<Compact>(s, t, pos);
            if (i>=0 && i<s.particleCapacity
                && (Compact?s.compactPStatus[i]:s.pStatus[i])!=0
                && (Compact?s.compactPCellId[i]:s.pCellId[i])==t.cell
                && (Compact?s.compactPStuck[i]:s.pStuck[i])!=0) local = true;
        }
        const bool contact = __syncthreads_or(local) != 0;
        if (threadIdx.x == 0) s.csrHeavyPartials[8u*static_cast<size_t>(task)] = contact ? 1 : 0;
    }
};

template<bool Compact>
__global__ void markPressureContactTilesKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    __shared__ CsrReductionTask descriptor;
    PressureContactTileOperation<Compact> operation{&descriptor};
    runCsrPersistentQueue(s, *s.csrHeavyTaskCount, operation);
}

__global__ void foldPressureContactTilesKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells) return;
    const int first = s.csrCellTaskOffset[c], end = first + s.csrCellTaskCount[c];
    int contact = 0;
    for (int task = first; task < end && !contact; ++task)
        contact = s.csrHeavyPartials[8u*static_cast<size_t>(task)] != 0;
    s.pressureCellHasContact[c] = contact;
}

template<bool FullMoments, bool Split, bool Compact>
struct PressureProjectionTileOperation
{
    CsrReductionTask* current;
    PressureTime dt;
    __device__ bool prepare(DeviceState& s, const int task)
    {
        *current = s.csrReductionTasks[task];
        return s.pressureCellHasContact[current->cell] != 0;
    }
    __device__ void execute(DeviceState& s, const int task)
    {
        using Operation = ConstrainedPressureOperation<FullMoments>;
        constexpr auto directory = Split ? PressureDirectory::Split : PressureDirectory::Full;
        const CsrReductionTask t = *current;
        const int c = t.cell;
        typename Operation::Shared shared;
        PressureParameters q;
        Operation::template prepare<directory>(s, c, dt, shared, q);
        typename Operation::Accumulator accumulator{};
        for (int pos = t.range.begin + threadIdx.x; pos < t.range.end; pos += blockDim.x)
            Operation::template visit<Split,Compact>(s, c, csrTaskParticle<Compact>(s, t, pos),
                q.active, q.ux0, q.uy0, q.uz0, q.ux1, q.uy1, q.uz1,
                q.theta1, q.thermalScale, q.thetaScale, q.resolved, accumulator);
        extern __shared__ PressureReal pressureWarpPartials[];
        reducePressureParticleMomentsDevice<FullMoments>(accumulator.moments, accumulator.count, pressureWarpPartials);
        if (threadIdx.x != 0) return;
        if (s.csrCellTaskCount[c] == 1)
        {
            publishPressureParticleMomentsDevice<FullMoments>(s, c, accumulator.moments, accumulator.count);
            return;
        }
        for (int component = 0; component < (FullMoments ? 7 : 4); ++component)
            s.csrHeavyPartials[8u*static_cast<size_t>(task) + component] = accumulator.moments[component];
        s.csrHeavyPartials[8u*static_cast<size_t>(task) + 7] = static_cast<PressureReal>(accumulator.count);
    }
};

template<bool FullMoments, bool Split, bool Compact>
__global__ void projectPressureTilesKernel(DeviceState* sp, const PressureTime requestedDt)
{
    DeviceState& s = *sp;
    __shared__ CsrReductionTask descriptor;
    PressureProjectionTileOperation<FullMoments,Split,Compact> operation
        {&descriptor, ugkwp::particleResidentStepDt(s, requestedDt)};
    runCsrPersistentQueue(s, *s.csrHeavyTaskCount, operation);
}

template<bool FullMoments>
struct PressureProjectionFoldOperation
{
    __device__ bool prepare(DeviceState& s, const int multiIndex)
    {
        return s.pressureCellHasContact[s.csrMultiTaskCellList[multiIndex]] != 0;
    }
    __device__ void execute(DeviceState& s, const int multiIndex)
    {
        const int c = s.csrMultiTaskCellList[multiIndex];
        PressureReal moments[FullMoments ? 7 : 4] = {};
        int count = 0;
        const int first = s.csrCellTaskOffset[c], end = first + s.csrCellTaskCount[c];
        for (int task = first + threadIdx.x; task < end; task += blockDim.x)
        {
            for (int component = 0; component < (FullMoments ? 7 : 4); ++component)
                moments[component] += s.csrHeavyPartials[8u*static_cast<size_t>(task) + component];
            count += static_cast<int>(s.csrHeavyPartials[8u*static_cast<size_t>(task) + 7]);
        }
        extern __shared__ PressureReal pressureWarpPartials[];
        reducePressureParticleMomentsDevice<FullMoments>(moments, count, pressureWarpPartials);
        if (threadIdx.x == 0) publishPressureParticleMomentsDevice<FullMoments>(s, c, moments, count);
    }
};

template<bool FullMoments>
__global__ void foldPressureProjectionTilesKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    PressureProjectionFoldOperation<FullMoments> operation;
    runCsrPersistentQueue(s, *s.csrHeavyCellCount, operation);
}

template<bool FullMoments, bool Split, bool Compact>
cudaError_t launchPressureProjectionTiles(DeviceState* s, const PressureTime dt, const int block)
{
    const auto stream = ugkp::gpu::particleRecordingStream(s);
    const size_t shared = (FullMoments?7u:4u)*static_cast<size_t>((block+31)/32)*sizeof(PressureReal);
    const int cellGrid = (s->nCells + block - 1)/block;
    const int foldGrid = s->multiprocessorCount < s->nCells ? s->multiprocessorCount : s->nCells;
    cudaError_t err;
    if constexpr (Compact)
    {
        err = resetCsrPersistentQueue(s, stream);
        if (err != cudaSuccess) return err;
        markPressureContactTilesKernel<true><<<s->csrHeavyWorkerGrid,block,0,stream>>>(s->deviceState);
        foldPressureContactTilesKernel<<<cellGrid,block,0,stream>>>(s->deviceState);
    }
    else
    {
        err = markPressureContactCells<!FullMoments>(s, stream);
        if (err != cudaSuccess) return err;
    }
    err = resetCsrPersistentQueue(s, stream);
    if (err != cudaSuccess) return err;
    projectPressureTilesKernel<FullMoments,Split,Compact><<<s->csrHeavyWorkerGrid,block,shared,stream>>>(s->deviceState, dt);
    err = resetCsrPersistentQueue(s, stream);
    if (err != cudaSuccess) return err;
    foldPressureProjectionTilesKernel<FullMoments><<<foldGrid,block,shared,stream>>>(s->deviceState);
    return cudaGetLastError();
}

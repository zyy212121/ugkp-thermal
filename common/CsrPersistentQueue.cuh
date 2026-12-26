#pragma once
#include "GpuTaskDispatch.cuh"

template<class State,class Operation>
__device__ __forceinline__ void runCsrPersistentQueue
(State& s,int count,Operation& operation)
{
    runGpuBlockQueue({s.csrHeavyTaskCursor},count,s,operation);
}

template<class State>
inline cudaError_t resetCsrPersistentQueue(State* s,cudaStream_t stream=nullptr)
{
    return cudaMemsetAsync(s->csrHeavyTaskCursor, 0, sizeof(int),stream);
}

template<class State>
__host__ __device__ inline int csrCellFoldGrid(const State& s)
{
    return s.csrHeavyWorkerGrid<s.nCells ? s.csrHeavyWorkerGrid : s.nCells;
}

template<class State,class Operation>
__device__ __forceinline__ void runCsrCellFolds(State& s,Operation& operation)
{
    const unsigned count=*s.csrHeavyCellCount;
    const unsigned stride=csrCellFoldGrid(s);
    for (unsigned index=blockIdx.x;index<count;index+=stride)
    {
        if (operation.prepare(s,int(index))) operation.execute(s,int(index));
        if (index+stride<count) __syncthreads();
    }
}

#pragma once





template<class State, class Operation>
__device__ __forceinline__ void runCsrPersistentQueue
(State& s, const int count, Operation& operation)
{
    __shared__ int task;
    __shared__ int valid;
    for (;;)
    {
        if (threadIdx.x == 0)
        {
            task = atomicAdd(s.csrHeavyTaskCursor, 1);
            valid = task < count && operation.prepare(s, task);
        }
        __syncthreads();
        if (task >= count) return;
        if (valid) operation.execute(s, task);
        __syncthreads();
    }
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

#pragma once

inline int particleWorkBlocks(int capacity, int itemsPerBlock, int residentBlocks)
{
    const int blocks = capacity/itemsPerBlock + (capacity % itemsPerBlock != 0);
    return blocks < residentBlocks ? blocks : residentBlocks;
}

inline int allocatePackingTasks(DeviceState* s, size_t nc, size_t nf)
{
    int device = 0, multiprocessors = 0, residentThreads = 0;
    cudaError_t attribute = cudaGetDevice(&device);
    if (attribute == cudaSuccess)
        attribute = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (attribute == cudaSuccess)
        attribute = cudaDeviceGetAttribute(&residentThreads, cudaDevAttrMaxThreadsPerMultiProcessor, device);
    const size_t residentGrid = static_cast<size_t>(multiprocessors)
        *static_cast<size_t>(residentThreads/s->reductionBlockThreads);
    const size_t sectionCapacity = residentGrid + 2u*nf;
    const size_t taskCapacity = residentGrid + nc + sectionCapacity;
    if (attribute != cudaSuccess || residentGrid == 0 || taskCapacity > 2147483647u)
    {
        setLastError("packing tile capacity", attribute != cudaSuccess ? attribute : cudaErrorInvalidValue);
        return 1;
    }
    s->packingTaskCapacity = static_cast<int>(taskCapacity);
    s->packingSectionCapacity = static_cast<int>(sectionCapacity);
    int rc = 0;
    rc |= allocate(s->packingTasks, taskCapacity, "cudaMalloc packing tile tasks");
    rc |= allocate(s->packingSectionMass, packingSectionNodes*sectionCapacity, "cudaMalloc packing section mass");
    rc |= allocate(s->packingTaskFlag, taskCapacity, "cudaMalloc packing tile flags");
    rc |= allocate(s->packingFaceWork, nf, "cudaMalloc packing face work");
    rc |= allocate(s->packingWorkCounts, 8, "cudaMalloc packing work counts");
    return rc;
}

#pragma once

inline int particleWorkBlocks(int capacity, int itemsPerBlock, int residentBlocks, int waves = 1)
{
    const int blocks = capacity/itemsPerBlock + (capacity % itemsPerBlock != 0);
    const auto limit = static_cast<long long>(residentBlocks)*waves;
    return blocks < limit ? blocks : static_cast<int>(limit);
}

inline int particleStreamingBlocks(const DeviceState* s, int residentBlocks)
{
    constexpr int waves = 4;
    return particleWorkBlocks(s->particleCapacity, s->particleBlockThreads, residentBlocks, waves);
}

inline int independentParticleThreads(const DeviceState* s,int tasks,int threads)
{
    while (threads>1 && tasks<threads*s->multiprocessorCount) threads/=2;
    return threads;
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

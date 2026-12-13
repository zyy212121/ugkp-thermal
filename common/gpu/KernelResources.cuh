#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

namespace ugkp { namespace gpu {
struct KernelResources
{
    int multiprocessors = 0;
    int blocksPerMultiprocessor = 0;
};

template<class Kernel>
cudaError_t kernelResources(Kernel kernel, int blockThreads, std::size_t dynamicSharedBytes, KernelResources& result)
{
    int device = 0;
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    struct Entry { int device, threads; std::size_t shared; Kernel kernel; KernelResources resources; };
    static thread_local std::vector<Entry> cache;
    for (const auto& entry : cache)
    {
        if (entry.device == device && entry.threads == blockThreads
            && entry.shared == dynamicSharedBytes && entry.kernel == kernel)
        {
            result = entry.resources;
            return cudaSuccess;
        }
    }
    KernelResources resources;
    error = cudaDeviceGetAttribute(&resources.multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (error != cudaSuccess) return error;
    error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resources.blocksPerMultiprocessor,
        kernel, blockThreads, dynamicSharedBytes);
    if (error != cudaSuccess) return error;
    cache.push_back({device, blockThreads, dynamicSharedBytes, kernel, resources});
    result = resources;
    return cudaSuccess;
}
}}

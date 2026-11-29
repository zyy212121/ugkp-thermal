#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "GpuBlockComponentReduction.cuh"

static void check(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

__host__ __device__ static float inputValue(int lane, int component)
{
    if (component % 4 == 0) return -0.0f;
    const unsigned x = (unsigned(lane)*48611u + unsigned(component)*65537u) % 100003u;
    return float(int(x) - 50000) * (lane % 3 == 0 ? 0.03125f : 16384.f);
}

template<int Components>
__global__ void reduce(float* output)
{
    float values[Components];
    for (int k = 0; k < Components; ++k) values[k] = inputValue(threadIdx.x, k);
    extern __shared__ float scratch[];
    blockReduceComponentSums(values, scratch);
    if (threadIdx.x == 0)
        for (int k = 0; k < Components; ++k) output[k] = values[k];
}

static float warpSum(std::array<float, 32> values, int count)
{
    for (int offset = 16; offset; offset >>= 1)
    {
        for (int lane = 0; lane < offset; ++lane)
        {
#if GPU_BLOCK_REDUCTION_PRUNED_TREE
            if (lane + offset >= count) continue;
#endif
            values[lane] += values[lane + offset];
        }
    }
    return values[0];
}

template<int Components>
static void verify(int threads)
{
    const int warps = threads/32;
    float* device;
    check(cudaMalloc(&device, Components*sizeof(float)));
    reduce<Components><<<1, threads, Components*warps*sizeof(float)>>>(device);
    check(cudaGetLastError());
    std::vector<float> observed(Components);
    check(cudaMemcpy(observed.data(), device, Components*sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaFree(device));

    for (int k = 0; k < Components; ++k)
    {
        std::array<float, 32> partials{};
        for (int warp = 0; warp < warps; ++warp)
        {
            std::array<float, 32> values;
            for (int lane = 0; lane < 32; ++lane) values[lane] = inputValue(32*warp + lane, k);
            partials[warp] = warpSum(values, 32);
        }
        const float expected = warpSum(partials, warps);
        if (std::memcmp(&expected, &observed[k], sizeof(float)) != 0)
        {
            std::fprintf(stderr, "sum mismatch for block %d, component %d/%d\n", threads, k, Components);
            std::exit(2);
        }
    }
}

int main()
{
    for (int threads : {32, 64, 96, 128, 160, 256, 416, 512, 672, 1024})
    {
        verify<1>(threads);
        verify<5>(threads);
        verify<8>(threads);
    }
    verify<37>(96);
    verify<37>(256);
}

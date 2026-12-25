#pragma once

template<int NumComponents, class ReductionReal>
__device__ __forceinline__ void warpReduceComponentSums(ReductionReal (&sums)[NumComponents])
{
    const int lane = threadIdx.x & 31;
    constexpr unsigned int fullWarpMask = 0xffffffffu;
    __syncwarp(fullWarpMask);

    for (int offset = 16; offset > 0; offset >>= 1)
    {
        #pragma unroll
        for (int component = 0; component < NumComponents; ++component)
        {
            const ReductionReal other =
                __shfl_down_sync(fullWarpMask, sums[component], offset);
#if GPU_BLOCK_REDUCTION_PRUNED_TREE
            if (lane < offset)
#else
            if (lane + offset < 32)
#endif
            {
                sums[component] += other;
            }
        }
    }
}

template<int NumComponents, class ReductionReal>
__device__ void blockReduceComponentSums
(
    ReductionReal (&sums)[NumComponents],
    ReductionReal* warpPartials
)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warpCount = (blockDim.x + 31)/32;
    constexpr unsigned int fullWarpMask = 0xffffffffu;

    if ((blockDim.x & 31) != 0)
    {
        asm("trap;");
    }
    warpReduceComponentSums(sums);

    if (warpCount == 1)
    {
#if !GPU_BLOCK_REDUCTION_PRUNED_TREE

        if (lane == 0)
        {
            #pragma unroll
            for (int component = 0; component < NumComponents; ++component)
                sums[component] += ReductionReal(0);
        }
#endif
        return;
    }

    if (lane == 0)
    {
        #pragma unroll
        for (int component = 0; component < NumComponents; ++component)
        {
            warpPartials[component*warpCount + warp] = sums[component];
        }
    }

    __syncthreads();



    const int shift = 32 - __clz(warpCount - 1);
    const int width = 1 << shift;
    const int column = lane & (width - 1);
    const int groupsPerBlock = int(blockDim.x) >> shift;
    for (int base = 0; base < NumComponents; base += groupsPerBlock)
    {
        const int component = base + (int(threadIdx.x) >> shift);
        if (base + ((warp*32) >> shift) < NumComponents)
        {
            ReductionReal value = component < NumComponents && column < warpCount
                ? warpPartials[component*warpCount + column] : ReductionReal(0);
#if !GPU_BLOCK_REDUCTION_PRUNED_TREE
            if (width < 32) value += ReductionReal(0);
#endif
            for (int offset = width >> 1; offset; offset >>= 1)
            {
                const ReductionReal other =
                    __shfl_down_sync(fullWarpMask, value, offset, width);
#if GPU_BLOCK_REDUCTION_PRUNED_TREE
                if (column < offset && column + offset < warpCount)
#else
                if (column < offset)
#endif
                    value += other;
            }
            if (column == 0 && component < NumComponents)
                warpPartials[component*warpCount] = value;
        }
    }
    if (NumComponents*width <= 32)
    {
        if (warp == 0) __syncwarp(fullWarpMask);
    }
    else
    {
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        #pragma unroll
        for (int component = 0; component < NumComponents; ++component)
            sums[component] = warpPartials[component*warpCount];
    }
}

template<int NumComponents, class ReductionReal>
__device__ __forceinline__ void blockReduceRowComponentSums
(
    ReductionReal (&sums)[NumComponents],
    ReductionReal* warpPartials,
    const int count
)
{
    if (count > warpSize)
    {
        blockReduceComponentSums(sums, warpPartials);
    }
    else if (count > 1 && threadIdx.x < warpSize)
    {
        warpReduceComponentSums(sums);
    }
}

#pragma once
#include "GpuParticleBufferCommit.cuh"
#include "gpu/AdvanceState.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cstring>
#include <type_traits>

namespace {

static_assert(ParticleFieldExtension::relocatable<DeviceState>());

template<class Visit>
__host__ __device__ __forceinline__ void visitResidentParticleColumns(DeviceState& s, Visit visit)
{
    forEachParticleColumn(s, [&](auto*& field, auto*&) { visit(field); });
}

template<class Clock>
__global__ void selectParticleCellLayout
(
    DeviceState* sp, Clock clock,
    const unsigned columnCount
)
{
    auto& s = *sp;
    const int n = *s.particleCountDevice;
    std::uint64_t step = 0;
    const auto last = s.lastParticleLayoutStep;
    const unsigned cost = 2*columnCount;
    if (!s.preBaseDirectoryReady || ugkp::diagnostics::hasFatal(s.diagnostics)
        || !clock(s,step)
        || n < int(blockDim.x) || n < s.particleWorkGrid*s.particleBlockThreads
        || (last && (step <= last || step-last < cost)))
    {
        if (!threadIdx.x) s.particleLayoutDue = false;
        return;
    }

    constexpr int sectorSlots = 32/sizeof(GpuReal);
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    const int group = (std::uint64_t(n/warpSize)*warp)/(blockDim.x/warpSize);
    const int slot = s.preBaseParticleIndex[group*warpSize+lane];
    const unsigned sectors = __match_any_sync(0xffffffffu, slot/sectorSlots);
    const unsigned cells = __match_any_sync(0xffffffffu, s.pCellId[slot]);
    const int reads = __syncthreads_count(lane == __ffs(sectors)-1);
    const int runs = __syncthreads_count(lane == __ffs(cells)-1);
    if (!threadIdx.x)
    {
        const int ideal = blockDim.x/sectorSlots;
        const int waste = reads-ideal;
        const bool move = 2*runs < int(blockDim.x) && waste >= ideal
            && (!last || (step-last)*waste >= cost*blockDim.x);
        if (move) s.lastParticleLayoutStep = step;
        s.particleLayoutDue = move;
    }
}

__global__ void rebuildParticleCellLayout(DeviceState* sp)
{
    auto& s = *sp;
    if (!s.particleLayoutDue) return;
    const auto grid = cooperative_groups::this_grid();
    const unsigned count = *s.particleCountDevice;
    const unsigned first = blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned stride = blockDim.x*gridDim.x;
    visitResidentParticleColumns(s, [&](auto* field) {
        using T = std::remove_pointer_t<decltype(field)>;
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 2*sizeof(int));
        for (unsigned i = first; i < count; i += stride)
        {
            int words[2] = {};
            const T value = field[s.preBaseParticleIndex[i]];
            memcpy(words, &value, sizeof(T));
            ugkp::particleSlotScratch(s)[i] = words[0];
            if constexpr (sizeof(T) > sizeof(int)) s.compactPCellId[i] = words[1];
        }
        grid.sync();
        for (unsigned i = first; i < count; i += stride)
        {
            int words[2] = {};
            words[0] = ugkp::particleSlotScratch(s)[i];
            if constexpr (sizeof(T) > sizeof(int)) words[1] = s.compactPCellId[i];
            T value;
            memcpy(&value, words, sizeof(T));
            field[i] = value;
        }
        grid.sync();
    });

    for (unsigned i = first; i < count; i += stride)
    {
        if (s.preBaseParticleIndex[i]!=i) s.particleDynamics.invalidateEddySample(i);
        s.compactPCellId[s.preBaseParticleIndex[i]] = i;
        s.preBaseParticleIndex[i] = i;
    }
    grid.sync();
    ParticleFieldExtension::remapPublished(s, s.compactPCellId, first, stride);
}

template<class Clock>
cudaGraphNode_t appendParticleCellLayout
(
    DeviceState* s, cudaStream_t stream, Clock clock,
    cudaGraph_t graph, cudaGraphNode_t previous
)
{
    using namespace ugkp::gpu::executionGraphDetail;
    const int block = s->particleBlockThreads;
    if (!s->preBaseParticleIndex || s->particleCapacity < s->particleWorkGrid*block) return previous;
    int device = 0, cooperative = 0, resident = 0;
    checked(cudaGetDevice(&device));
    checked(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
    if (!cooperative) return previous;
    checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, rebuildParticleCellLayout, block, 0));
    const int grid = std::min(s->particleWorkGrid, resident*s->multiprocessorCount);
    if (!grid) return previous;

    unsigned columns = 0;
    visitResidentParticleColumns(*s, [&](auto*) { ++columns; });
    return appendRecorded(graph, {previous}, stream, [&] {
        selectParticleCellLayout<<<1,512,0,stream>>>(s->deviceState, clock, columns);
        checked(cudaGetLastError());
        void* args[] = {&s->deviceState};
        checked(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(rebuildParticleCellLayout),
            dim3(grid), dim3(block), args, 0, stream));
    });
}
}

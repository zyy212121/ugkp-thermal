#pragma once
#include "../GpuParticleFields.cuh"
#include "../gpu/AdvanceState.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cstring>
#include <type_traits>

namespace {

// Only at a completed transport boundary. The survivor CSR then describes a
// permutation of [0, count), including donors moved into holes in the prefix.
// Use the same field registry as tail filling. Cold profiles stay in their
// handle pool. Eddy samples are a cache keyed by identity and eddy number.
template<class Visit>
__host__ __device__ __forceinline__ void visitResidentParticleColumns(DeviceState& s, Visit visit)
{
#define UGKP_VISIT_COLUMN(field, compact, value) visit(s.field);
    GPU_PARTICLE_FIELDS_PRIMARY_BEFORE_CONTACT(UGKP_VISIT_COLUMN)
    GPU_PARTICLE_FIELDS_PRIMARY_AFTER_CONTACT(UGKP_VISIT_COLUMN)
    GPU_PARTICLE_FIELDS_CONTACT_SCALAR(UGKP_VISIT_COLUMN)
    GPU_PARTICLE_FIELDS_SEPARATE_AGE(UGKP_VISIT_COLUMN)
    GPU_PARTICLE_FIELDS_IDENTITY(UGKP_VISIT_COLUMN)
#undef UGKP_VISIT_COLUMN
    if (s.pThermalEnthalpyResidual) visit(s.pThermalEnthalpyResidual);
    if (s.pColdHandle) visit(s.pColdHandle);
    if (s.particleEddyClock) visit(s.particleEddyClock);
}

__global__ void selectParticleCellLayout
(
    DeviceState* sp, const ugkp::gpu::AdvanceState* clock,
    const unsigned columnCount
)
{
    using ugkp::gpu::AdvanceStage;
    auto& s = *sp;
    const int n = *s.particleCountDevice;
    const auto step = clock->steps + (clock->stage == AdvanceStage::gasParticle);
    const auto last = s.lastParticleLayoutStep;
    // Charge two sectors per column per particle. One for a scattered read,
    // one for the index, staging traffic and contiguous store. Even a fully
    // scattered column cannot save more than one sector per particle per step.
    const unsigned cost = 2*columnCount;
    if (!s.preBaseDirectoryReady || ugkp::diagnostics::hasFatal(s.diagnostics)
        || (clock->stage != AdvanceStage::selectStep && clock->stage != AdvanceStage::gasParticle)
        || n < int(blockDim.x) || n < s.particleWorkGrid*s.particleBlockThreads
        || (last && (step <= last || step-last < cost)))
    {
        if (!threadIdx.x) s.particleLayoutDue = false;
        return;
    }

    // Sample entire warps spread across the directory. A sector contains
    // 32 bytes. Avoid paying for locality when most runs have just one slot.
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
        // The first scattered restart has no previous layout to amortize.
        // Thereafter budget against just one indirect scalar pass per step.
        const bool move = 2*runs < int(blockDim.x) && waste >= ideal
            && (!last || (step-last)*waste >= cost*blockDim.x);
        if (move) s.lastParticleLayoutStep = step;
        s.particleLayoutDue = move;
    }
}

// Both compact ranks are dead after tail filling. Stage one column at a
// time. The first barrier protects source slots from early overwrites, the
// second protects the scratch space from reuse by the following column.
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
            s.compactPStatus[i] = words[0];
            if constexpr (sizeof(T) > sizeof(int)) s.compactPCellId[i] = words[1];
        }
        grid.sync();
        for (unsigned i = first; i < count; i += stride)
        {
            int words[2] = {};
            words[0] = s.compactPStatus[i];
            if constexpr (sizeof(T) > sizeof(int)) words[1] = s.compactPCellId[i];
            T value;
            memcpy(&value, words, sizeof(T));
            field[i] = value;
        }
        grid.sync();
    });

    // Invert the old directory for wall references. Cell offsets and the
    // order of wall entries do not change. All captured addresses stay valid.
    for (unsigned i = first; i < count; i += stride)
    {
        s.compactPCellId[s.preBaseParticleIndex[i]] = i;
        s.preBaseParticleIndex[i] = i;
    }
    grid.sync();
    const unsigned bound = *s.wallBoundParticleCountDevice;
    for (unsigned i = first; i < bound; i += stride)
        s.wallBoundParticleIndex[i] = s.compactPCellId[s.wallBoundParticleIndex[i]];
}

cudaGraphNode_t appendParticleCellLayout
(
    DeviceState* s, ugkp::gpu::AdvanceGraphStorage& owner,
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
    return appendRecorded(graph, {previous}, owner.stream, [&] {
        selectParticleCellLayout<<<1,512,0,owner.stream>>>(s->deviceState, owner.state, columns);
        checked(cudaGetLastError());
        void* args[] = {&s->deviceState};
        checked(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(rebuildParticleCellLayout),
            dim3(grid), dim3(block), args, 0, owner.stream));
    });
}
}

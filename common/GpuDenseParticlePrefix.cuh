#pragma once

// The post-transport CSR contains exactly the surviving physical slots.
// Its integer offsets remain valid while moments and pressure use their counts.
__global__ void prepareDenseParticlePrefixKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if (ugkp::diagnostics::hasFatal(s.diagnostics)) return;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
#if GPU_OPERATOR_THERMAL
    if (i < s.nCells && s.csrHeavyReductionEnabled && s.collisionalPressureEnabled)
        s.pressureCellHasContact[i]=0;
#endif
    if (i < s.nCells && s.particleCapacity)
        s.cellParticleWrite[i] = s.cellParticleOffset[i];
    if (i <= s.nCells)
        s.preBaseCellOffset[i] = s.particleCapacity ? s.cellParticleOffset[i] : 0;
    if (i == 0)
    {
        *s.preBaseParticleCountDevice = s.particleCapacity ? s.cellParticleOffset[s.nCells] : 0;
        s.compactCountDevice[0] = 0;
        s.compactCountDevice[1] = 0;
        ParticleFieldExtension::clearPublished(s);
    }
}

__device__ __forceinline__ void indexDenseParticleSlot(DeviceState& s,int i,int pos,int count)
{
    if (pos < 0)
    {
        if (i < count) ugkp::particleSlotScratch(s)[atomicAdd(s.compactCountDevice,1)] = i;
        return;
    }
    s.preBaseParticleIndex[pos] = i;
#if GPU_OPERATOR_THERMAL
    if (s.pStuck[i]!=0 && s.csrHeavyReductionEnabled && s.collisionalPressureEnabled)
        atomicExch(s.pressureCellHasContact+s.pCellId[i],1);
#endif
    if (i < count) ParticleFieldExtension::publish<true>(s,i);
    else ugkp::particleSlotScratch(s)[count + atomicAdd(s.compactCountDevice+1,1)] = pos;
}

__global__ void fillDenseParticleHolesKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if (ugkp::diagnostics::hasFatal(s.diagnostics)) return;
    const int count = *s.preBaseParticleCountDevice;
    const int holes = s.compactCountDevice[0];
    // Every missing survivor in the prefix has exactly one survivor in the tail.
    if (holes != s.compactCountDevice[1]) asm("trap;");
    for (unsigned k = blockIdx.x*blockDim.x + threadIdx.x;
         k < static_cast<unsigned>(holes); k += gridDim.x*blockDim.x)
    {
        const int dst = ugkp::particleSlotScratch(s)[k];
        const int logical = ugkp::particleSlotScratch(s)[count + k];
        const int source = s.preBaseParticleIndex[logical];
        copyCellLocalParticle<true>(s, source, s.pCellId[source], dst);
        s.preBaseParticleIndex[logical] = dst;
        s.pStatus[source] = 0;
    }
    // No thread in this kernel reads the old live count or the ready flag.
    // Consumers are ordered after completion of this entire kernel.
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        *s.particleCountDevice = count;
        s.preBaseDirectoryReady = 1;
    }
}

int publishDenseParticlePrefix(DeviceState* s, const int block, cudaStream_t stream)
{
    const int cells = s->nCells/block + 1;
    const int grid = s->particleWorkGrid > 0 ? s->particleWorkGrid : 1;
    if (!s->particleWorkGrid)
        prepareDenseParticlePrefixKernel<<<cells, block, 0, stream>>>(s->deviceState);
    fillDenseParticleHolesKernel<<<grid, s->particleBlockThreads, 0, stream>>>(s->deviceState);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) setLastError("publish dense particle prefix", error);
    return error != cudaSuccess;
}

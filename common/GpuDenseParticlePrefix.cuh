#pragma once

// The post-transport CSR contains exactly the surviving physical slots.
// Its integer offsets remain valid while moments and pressure use their counts.
__global__ void prepareDenseParticlePrefixKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if (ugkp::diagnostics::hasFatal(s.diagnostics)) return;
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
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

__global__ void indexDenseParticlePrefixKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if (ugkp::diagnostics::hasFatal(s.diagnostics)) return;
    const int count = *s.preBaseParticleCountDevice;
    const int oldCount = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for (unsigned pos = blockIdx.x*blockDim.x + threadIdx.x;
         pos < static_cast<unsigned>(count); pos += gridDim.x*blockDim.x)
    {
        const int source = s.sortedParticleIndex[pos];
        if (source < 0 || source >= oldCount) asm("trap;");
        s.preBaseParticleIndex[pos] = source;

        // Full-directory count left a negative rank for each rejected slot.
        // The ranks read here are strictly below count; donor tickets use the tail.
        if (oldCount != count && s.compactPCellId[pos] < 0)
        {
            const int hole = atomicAdd(s.compactCountDevice, 1);
            s.compactPStatus[hole] = static_cast<int>(pos);
        }
        if (source < count)
        {
            ParticleFieldExtension::publish<true>(s, source);
        }
        else
        {
            const int donor = atomicAdd(s.compactCountDevice + 1, 1);
            s.compactPCellId[count + donor] = static_cast<int>(pos);
        }
    }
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
        const int dst = s.compactPStatus[k];
        const int logical = s.compactPCellId[count + k];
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
    prepareDenseParticlePrefixKernel<<<cells, block, 0, stream>>>(s->deviceState);
    indexDenseParticlePrefixKernel<<<grid, s->particleBlockThreads, 0, stream>>>(s->deviceState);
    fillDenseParticleHolesKernel<<<grid, s->particleBlockThreads, 0, stream>>>(s->deviceState);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) setLastError("publish dense particle prefix", error);
    return error != cudaSuccess;
}

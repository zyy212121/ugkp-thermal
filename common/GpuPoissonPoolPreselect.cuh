#pragma once
#include <algorithm>
#include "GpuParticleCellReduction.cuh"
#include "GpuPoolSelection.cuh"

template<bool Directory>
__global__ void selectResidentPoissonPoolKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int count = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    const unsigned threads=blockDim.x;
    for (unsigned i=blockIdx.x*threads+threadIdx.x;i<unsigned(count);i+=threads*gridDim.x)
    {
        const int c=s.pStatus[i]!=0 ? s.pCellId[i] : -1;
        bool selected=false;
        if (c>=0 && c<s.nCells)
        {
            const GpuReal probability = s.collisionStepRates[c].probability;
            unsigned long long rng;
            if (probability > GpuReal(0) && selectPoissonPoolParticle<false>(s, i, c, probability, rng))
            {
                if constexpr(Directory) {
                    selected=true;
                    if(particleGroupLeader(c))atomicExch(s.poissonPoolSampleTargetCount+c,1);
                } else s.pStatus[i]=2;
            }
        }
        if constexpr(Directory) {
            const unsigned lane=threadIdx.x%warpSize;
            const unsigned valid=min(unsigned(warpSize),unsigned(count)-(i-lane));
            const unsigned mask=__ballot_sync(0xffffffffu>>(warpSize-valid),selected);
            if(!lane)reinterpret_cast<unsigned*>(ugkp::particleSlotScratch(s))[i/warpSize]=mask;
        }
    }
}

inline int launchResidentPoissonPoolPreselect(DeviceState* s,int particleGrid,cudaStream_t stream)
{
    if(s->csrCellLocalPathEnabled) {
        const int width=std::max(32,s->particleBlockThreads/32*32);
        selectResidentPoissonPoolKernel<true><<<particleStreamingBlocks(s,particleGrid),width,0,stream>>>(s->deviceState);
    } else {
        selectResidentPoissonPoolKernel<false><<<particleGrid,s->particleBlockThreads,0,stream>>>(s->deviceState);
    }
    const cudaError_t err=cudaGetLastError();
    if(err!=cudaSuccess){setLastError("select resident Poisson pool",err);return 1;}
    return 0;
}

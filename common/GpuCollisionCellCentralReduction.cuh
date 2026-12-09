#pragma once
#include "ParticleBaseSlot.H"
#include "GpuCollisionCentralReduction.cuh"
__device__ int collisionDirectoryCount(const DeviceState& s,int c,int directory)
{
    if(!directory)return s.cellParticleOffset[c+1]-s.cellParticleOffset[c];
    const int base=s.preBaseCellOffset[c+1]-s.preBaseCellOffset[c];
    return base+(directory==2?0:s.cellParticleOffset[c+1]-s.cellParticleOffset[c]);
}
__device__ int collisionDirectoryParticle(const DeviceState& s,int c,int pos,int directory)
{
    if(!directory)return s.sortedParticleIndex[s.cellParticleOffset[c]+pos];
    const int base=s.preBaseCellOffset[c],count=s.preBaseCellOffset[c+1]-base;
    return pos<count?ugkp::particleBaseSlot(s,base+pos):s.sortedParticleIndex[s.cellParticleOffset[c]+pos-count];
}
template<bool SelectedPool>
__global__ void reduceCollisionCellCentralKernel(DeviceState* sp,int directory)
{
    DeviceState& s=*sp;const int c=blockIdx.x;
    constexpr int components = SelectedPool ? 6 : 5;
    GpuReal q[components] = {};
    const int count=collisionDirectoryCount(s,c,directory);
    for(int pos=threadIdx.x;pos<count;pos+=blockDim.x)
    {
        const int i=collisionDirectoryParticle(s,c,pos,directory);
        if(i<0||i>=s.particleCapacity||s.pCellId[i]!=c
           ||(SelectedPool?s.pStatus[i]!=2:s.pStatus[i]==0))continue;
        const GpuReal m=clampMin(finiteOr(s.pm[i],0.0f),0.0f);
        const GpuReal ux=finiteOr(s.pux[i],0.0f),uy=finiteOr(s.puy[i],0.0f),uz=finiteOr(s.puz[i],0.0f);
        const GpuReal theta=GPU_POOL_PARTICLE_THETA(s,i);
        GpuReal one[components] = {m, ux, uy, uz, 1.5f*m*theta};
        if constexpr (SelectedPool)
        {
            one[5] = collisionCountWord(1);
        }
        mergeCollisionMomentGroup<components,SelectedPool>(q,one);
    }
    extern __shared__ GpuReal scratch[];
    blockReduceCollisionMoments<components,SelectedPool>(q,scratch,count);
    if(!threadIdx.x)
    {
        if constexpr(SelectedPool)publishPoolCell<false>(s,c,q);
        else s.collisionCellMoments[c]={q[0],q[1],q[2],q[3],q[4]};
    }
}

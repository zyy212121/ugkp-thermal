#pragma once
#include "ParticleBaseSlot.H"
#include "GpuCollisionCentralReduction.cuh"
#include "CsrPersistentQueue.cuh"
#include "CsrTaskParticle.cuh"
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
__device__ __forceinline__ void mergeCollisionCentralParticle(DeviceState& s,int c,int i,GpuReal (&q)[SelectedPool?6:5])
{
    constexpr int components = SelectedPool ? 6 : 5;
    if(i<0||i>=s.particleCapacity||s.pCellId[i]!=c
       ||(SelectedPool?s.pStatus[i]!=2:s.pStatus[i]==0))return;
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
template<bool SelectedPool>
__global__ void reduceCollisionCellCentralKernel(DeviceState* sp,int directory)
{
    DeviceState& s=*sp;const int c=blockIdx.x;
    constexpr int components = SelectedPool ? 6 : 5;
    GpuReal q[components] = {};
    const int count=collisionDirectoryCount(s,c,directory);
    for(int pos=threadIdx.x;pos<count;pos+=blockDim.x)
        mergeCollisionCentralParticle<SelectedPool>(s,c,collisionDirectoryParticle(s,c,pos,directory),q);
    extern __shared__ GpuReal scratch[];
    blockReduceCollisionMoments<components,SelectedPool>(q,scratch,count);
    if(!threadIdx.x)
    {
        if constexpr(SelectedPool)publishPoolCell<false>(s,c,q);
        else s.collisionCellMoments[c]={q[0],q[1],q[2],q[3],q[4]};
    }
}

struct CollisionCentralPolicy
{
    static constexpr bool skipEmpty = false;
    __device__ void visit(DeviceState& s,int c,int i,GpuReal (&q)[5]) const
    {
        mergeCollisionCentralParticle<false>(s,c,i,q);
    }
    __device__ void publish(DeviceState& s,int c,const GpuReal (&q)[5]) const
    {
        s.collisionCellMoments[c]={q[0],q[1],q[2],q[3],q[4]};
    }
};

template<class Policy>
struct CsrCollisionMomentTask
{
    CsrReductionTask* current;GpuReal* scratch;Policy policy;
    __device__ bool prepare(DeviceState& s,int task)
    {
        *current=s.csrReductionTasks[task];
#if GPU_OPERATOR_THERMAL
        if (sizeof(GpuReal)==sizeof(float) && policy.skipEmpty)
        {
            if (s.csrCellTaskCount[current->cell] == 1)
                return s.poolThermalCount[current->cell] != 0;
            return collisionCountFromWord(s.csrCollisionPartials[8u*size_t(task)+5]) != 0;
        }
#endif
        return true;
    }
    __device__ void execute(DeviceState& s,int task)
    {
        const auto d=*current;GpuReal q[5]={};
        for(int pos=d.begin+threadIdx.x;pos<d.end;pos+=blockDim.x)
            policy.visit(s,d.cell,csrTaskParticle(s,d,pos),q);
        blockReduceCollisionMoments<5>(q,scratch,d.end-d.begin);
        if(!threadIdx.x)
        {
            if(s.csrCellTaskCount[d.cell]==1)policy.publish(s,d.cell,q);
            else for(int k=0;k<5;++k)s.csrCollisionPartials[8u*size_t(task)+k]=q[k];
        }
    }
};
template<class Policy>
struct CsrCollisionMomentFold
{
    GpuReal* scratch;Policy policy;
    __device__ bool prepare(DeviceState& s,int index)
    {
#if GPU_OPERATOR_THERMAL
        if (sizeof(GpuReal)==sizeof(float) && policy.skipEmpty)
            return s.poolThermalCount[s.csrMultiTaskCellList[index]] != 0;
#endif
        return true;
    }
    __device__ void execute(DeviceState& s,int index)
    {
        const int c=s.csrMultiTaskCellList[index];GpuReal q[5]={};
        const int first=s.csrCellTaskOffset[c],end=first+s.csrCellTaskCount[c];
        for(int task=first+threadIdx.x;task<end;task+=blockDim.x)
        {
            GpuReal other[5];
            for(int k=0;k<5;++k)other[k]=s.csrCollisionPartials[8u*size_t(task)+k];
            mergeCollisionMomentGroup(q,other);
        }
        blockReduceCollisionMoments<5>(q,scratch,end-first);
        if(!threadIdx.x)policy.publish(s,c,q);
    }
};
template<class Policy>
__global__ void reduceCollisionMomentTasksKernel(DeviceState* sp,Policy policy)
{
    __shared__ CsrReductionTask current;extern __shared__ GpuReal scratch[];
    CsrCollisionMomentTask<Policy> operation{&current,scratch,policy};
    runCsrPersistentQueue(*sp,*sp->csrHeavyTaskCount,operation);
}
template<class Policy>
__global__ void foldCollisionMomentTasksKernel(DeviceState* sp,Policy policy)
{
    DeviceState& s=*sp;
    const GpuReal empty[5]={};
    for(int c=blockIdx.x*blockDim.x+threadIdx.x;c<s.nCells;c+=blockDim.x*gridDim.x)
        if(s.csrCellTaskCount[c]==0)policy.publish(s,c,empty);
    extern __shared__ GpuReal scratch[];
    CsrCollisionMomentFold<Policy> operation{scratch,policy};
    runCsrPersistentQueue(s,*s.csrHeavyCellCount,operation);
}
template<class Policy>
cudaError_t launchCollisionMomentTasks(DeviceState* s,int block,Policy policy,cudaStream_t stream)
{
    const size_t sharedBytes=5u*size_t((block+31)/32)*sizeof(GpuReal);
    const int foldGrid=s->multiprocessorCount<s->nCells?s->multiprocessorCount:s->nCells;
    cudaError_t error=resetCsrPersistentQueue(s,stream);
    if(error!=cudaSuccess)return error;
    reduceCollisionMomentTasksKernel<<<s->csrHeavyWorkerGrid,block,sharedBytes,stream>>>(s->deviceState,policy);
    error=cudaGetLastError();
    if(error!=cudaSuccess)return error;
    error=resetCsrPersistentQueue(s,stream);
    if(error!=cudaSuccess)return error;
    foldCollisionMomentTasksKernel<<<foldGrid,block,sharedBytes,stream>>>(s->deviceState,policy);
    return cudaGetLastError();
}
int launchCollisionCellCentral(DeviceState* s,int block,int directory,cudaStream_t stream)
{
    cudaError_t error=cudaSuccess;
    if(s->csrHeavyReductionEnabled && s->particleCapacity>0)
        error=launchCollisionMomentTasks(s,block,CollisionCentralPolicy{},stream);
    else
    {
        reduceCollisionCellCentralKernel<false><<<s->nCells,block,6u*size_t((block+31)/32)*sizeof(GpuReal),stream>>>
            (s->deviceState,directory);
        error=cudaGetLastError();
    }
    if(error!=cudaSuccess){setLastError("collision cell central reduction",error);return 1;}
    return 0;
}

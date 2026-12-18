#pragma once
#include "HeavyDirectoryKind.H"
#include "ParticleBaseSlot.H"
#include "CsrPersistentQueue.cuh"
#include "GpuCollisionCellCentralReduction.cuh"


__device__ __forceinline__ void publishPoissonSampleMoments
(DeviceState& s,int c,const GPU_OPERATOR_REAL* q) {
    s.poolThermalMass[c]=q[0];
    s.poolThermalSumUx[c]=q[1];s.poolThermalSumUy[c]=q[2];
    s.poolThermalSumUz[c]=q[3];s.poolThermalSumU2[c]=q[4];
}
struct PoissonSamplePolicy {
    bool skipEmpty = false;
    __device__ void visit(DeviceState& s,int,int i,GpuReal (&q)[5]) const {
        sampleOnePoissonPoolParticle<false>(s,i,false,q);
    }
    __device__ void publish(DeviceState& s,int c,const GpuReal (&q)[5]) const {
        publishPoissonSampleMoments(s,c,q);
    }
};
__global__ void samplePoissonPoolCellsCentralKernel(DeviceState* sp,int directory,int thetaDrag)
{
    DeviceState& s=*sp;const int c=blockIdx.x;GpuReal q[5]={};
    const int count=ugkp::particleDirectoryCount(s,c,directory);
    for(int pos=threadIdx.x;pos<count;pos+=blockDim.x)
    {
        const int i=collisionDirectoryParticle(s,c,pos,directory);
        sampleOnePoissonPoolParticle<false>(s,i,thetaDrag!=0,q);
    }
    extern __shared__ GpuReal scratch[];
    blockReduceCollisionMoments(q,scratch,count);
    if(!threadIdx.x)publishPoissonSampleMoments(s,c,q);
}
#ifndef UGKP_SAMPLE_REDUCTION_DEVICE_ONLY
int launchPoissonPoolSampling(DeviceState* s,int block,int particleGrid,int directory,cudaStream_t stream) {
    const size_t sharedBytes=5u*size_t((block+31)/32)*sizeof(GpuReal);
    if(!s->csrCellLocalPathEnabled) {
        samplePoissonPoolCellsCentralKernel<<<s->nCells,block,sharedBytes,stream>>>(s->deviceState,0,0);
        const auto error=cudaGetLastError();
        if(error!=cudaSuccess){setLastError("sample Poisson particles",error);return 1;}
        return 0;
    }
    return launchCsrConditional(s,[&](cudaStream_t queue,bool heavy){
        cudaError_t error=cudaSuccess;
        if (heavy)
        {
            PoissonSamplePolicy policy{};
            policy.skipEmpty = directory==static_cast<int>(HeavyDirectoryKind::splitBaseAndInjection);
            error=launchCollisionMomentTasks(s,block,policy,queue);
        }
        else {

            samplePoissonPoolCellsCentralKernel<<<s->nCells,block,sharedBytes,queue>>>(s->deviceState,directory,0);
            error=cudaGetLastError();
        }
        if(error!=cudaSuccess){setLastError("CSR Poisson sampling moments",error);return 1;}
        return 0;
    });
}
#endif

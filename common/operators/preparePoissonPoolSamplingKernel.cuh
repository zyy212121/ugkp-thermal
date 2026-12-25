#pragma once
#include "GpuCollisionPoolTarget.cuh"

__global__ void preparePoissonPoolSamplingKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }

    preparePoissonPoolSamplingCell(s, c);
}

inline int launchPreparePoissonPoolSampling(DeviceState* s,const int grid,const int block,cudaStream_t stream)
{
    preparePoissonPoolSamplingKernel<<<grid,block,0,stream>>>(s->deviceState);
    const cudaError_t err=cudaGetLastError();
    if(err!=cudaSuccess){setLastError("preparePoissonPoolSamplingKernel launch",err);return 1;}
    return 0;
}

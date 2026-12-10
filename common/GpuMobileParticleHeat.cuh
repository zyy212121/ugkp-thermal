#pragma once
__global__ void markParticleContactHeatEpochKernel(DeviceState* sp)
{
    DeviceState& s=*sp;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
        s.particleContactHeatEpoch[i]=s.pStatus[i]==1
            && s.pStuck[i]!=Foam::gpuThermal::particleWallMobile;
}

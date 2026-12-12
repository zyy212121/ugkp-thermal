#pragma once
#include "ParticleWallCoverage.H"
#include "wall/ParticleWallFaceInteraction.H"

__global__ void rebuildWallBoundParticleDirectoryKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int nParticles = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for
    (
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        i < nParticles;
        i += blockDim.x*gridDim.x
    )
    {
        if
        (
            s.pStatus[i] == 0
         || s.pStuck[i] == Foam::gpuThermal::particleWallMobile
        )
        {
            continue;
        }
        Foam::gpuWall::publishWallBoundParticleIndex(s, i);
    }
}

__global__ void finalizeParticleWallContactAreaScaleKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int faceI = blockIdx.x*blockDim.x + threadIdx.x;
    if (faceI >= s.nFaces)
    {
        return;
    }

    GPU_OPERATOR_REAL scale = GPU_OPERATOR_R(1.0);
    if (particleWallFaceInteraction(s,faceI) != 0)
    {
        scale = ugkp::wallContactAreaScale<GPU_OPERATOR_REAL>
        (
            s.particleWallOccupiedContactArea[faceI], s.magSf[faceI],
            s.particleWallMaximumCoverage
        );
    }

    s.particleWallContactAreaScale[faceI] = scale;
}

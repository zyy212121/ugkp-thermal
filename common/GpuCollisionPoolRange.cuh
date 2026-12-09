#pragma once
#include "ParticleBaseSlot.H"

template<bool PoissonMode>
__device__ void accumulateCsrHeavyPoolTask
(
    DeviceState& s,
    const int c,
    const int begin,
    const int end,
    const bool directParticleIndex,
    const GPU_OPERATOR_REAL collisionProbability,
    GpuReal (&sums)[6],
    GpuReal* warpPartials
)
{
    GpuReal mass = GPU_OPERATOR_R(0.0);
    GpuReal momX = GPU_OPERATOR_R(0.0);
    GpuReal momY = GPU_OPERATOR_R(0.0);
    GpuReal momZ = GPU_OPERATOR_R(0.0);
    GpuReal energy = GPU_OPERATOR_R(0.0);
    GpuReal count = GPU_OPERATOR_R(0.0);

    if (!PoissonMode || collisionProbability > GPU_OPERATOR_R(0.0))
    {
        for (unsigned int cursor = static_cast<unsigned int>(begin) + threadIdx.x;
         cursor < static_cast<unsigned int>(end); cursor += blockDim.x)
    {
        const int pos = static_cast<int>(cursor);
            const int i = directParticleIndex
              ? ugkp::particleBaseSlot(s, pos)
              : s.sortedParticleIndex[pos];
            accumulateOnePoolParticle<PoissonMode>
            (
                s, c, i, collisionProbability,
                mass, momX, momY, momZ, energy, count
            );
        }
    }

    sums[0] = mass;
    sums[1] = momX;
    sums[2] = momY;
    sums[3] = momZ;
    sums[4] = energy;
    sums[5] = count;
    blockReduceCollisionMoments<6,true>(sums, warpPartials,end-begin);
}

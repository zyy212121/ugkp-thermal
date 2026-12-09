#pragma once
#include "GpuCollisionCentralReduction.cuh"
enum class PoolReductionTopology { sharedTree, warpComponents };
template<PoolReductionTopology Topology>
__device__ __forceinline__ void reducePoolMoments
(GpuReal (&sums)[6], GpuReal* scratch, int length=INT_MAX)
{
    blockReduceCollisionMoments<6,true>(sums, scratch,length);
}
template<bool Add>
__device__ __forceinline__ void publishPoolCell
(DeviceState& s, const int c, const GpuReal (&sums)[6])
{
    if constexpr (Add)
    {
        const auto merged=mergeCollisionCentralMoments(
            {s.poissonPoolMass[c],s.poissonPoolMomX[c],s.poissonPoolMomY[c],
             s.poissonPoolMomZ[c],s.poissonPoolEnergy[c]},
            {sums[0],sums[1],sums[2],sums[3],sums[4]});
        s.poissonPoolMass[c]=merged.mass;
        s.poissonPoolMomX[c]=merged.ux;s.poissonPoolMomY[c]=merged.uy;
        s.poissonPoolMomZ[c]=merged.uz;s.poissonPoolEnergy[c]=merged.q;
        s.poolThermalCount[c] += collisionCountFromWord(sums[5]);
    }
    else
    {
        s.poissonPoolMass[c] = sums[0];
        s.poissonPoolMomX[c] = sums[1];
        s.poissonPoolMomY[c] = sums[2];
        s.poissonPoolMomZ[c] = sums[3];
        s.poissonPoolEnergy[c] = sums[4];
        s.poolThermalCount[c] = collisionCountFromWord(sums[5]);
    }
}
__device__ __forceinline__ void publishPoolPartial
(DeviceState& s, const int task, const GpuReal (&sums)[6])
{
    #pragma unroll
    for (int k=0; k<6; ++k) s.csrCollisionPartials[8u*static_cast<size_t>(task)+k] = sums[k];
}
__device__ __forceinline__ void zeroPoolPartial(DeviceState& s, const int task)
{
    const GpuReal zero[6] = {};
    publishPoolPartial(s, task, zero);
}

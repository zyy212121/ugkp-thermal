#pragma once

#include "GpuCollisionProbability.cuh"

template<bool Dispersion>
__global__ void clearPoissonThermalPoolKernel(DeviceState* sp, const GPU_OPERATOR_TIME dt, const int directory)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
#if GPU_POOL_REPORT_PRETRANSPORT_COUNT && defined(UGKP_DEVELOPMENT_PROBES)
    if (c == 0 && s.diagnosticPreTransportParticleCount != nullptr)
    {
        *s.diagnosticPreTransportParticleCount =
            clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    }
#endif
    if (c >= s.nCells)
    {
        return;
    }

    if (s.csrCellLocalPathEnabled)
    {
        s.cellParticleCount[c] = ugkp::particleDirectoryCount(s,c,directory);
        if (!c) s.cellParticleCount[s.nCells] = 0;
    }

    // All consumers use the same pre-collision state and time interval.
    s.poissonCellCollisionProbability[c] = poissonCollisionProbabilityForCell(s, c, dt);
#ifdef GPU_PAIRED_PARTICLE_HEAT
    clearPairedParticleHeatCell(s, c);
#endif
    if constexpr (Dispersion)
        prepareParticleCellEddy(s, c, ugkwp::particleResidentStepDt(s, dt));
    s.poolThermalCount[c] = 0;
    s.poolThermalSumUx[c] = GPU_OPERATOR_R(0.0);
    s.poolThermalSumUy[c] = GPU_OPERATOR_R(0.0);
    s.poolThermalSumUz[c] = GPU_OPERATOR_R(0.0);
    s.poolThermalSumU2[c] = GPU_OPERATOR_R(0.0);
    s.poolThermalMass[c] = GPU_OPERATOR_R(0.0);
    s.poissonPoolSampleTargetCount[c] = 0;
    s.poissonPoolMass[c] = GPU_OPERATOR_R(0.0);
    s.poissonPoolMomX[c] = GPU_OPERATOR_R(0.0);
    s.poissonPoolMomY[c] = GPU_OPERATOR_R(0.0);
    s.poissonPoolMomZ[c] = GPU_OPERATOR_R(0.0);
    s.poissonPoolEnergy[c] = GPU_OPERATOR_R(0.0);
}

inline void launchClearPoissonThermalPool(DeviceState* s,int grid,int block,cudaStream_t stream,GpuTime dt,int directory)
{
    if (s->particleDynamics.dispersion)
        clearPoissonThermalPoolKernel<true><<<grid,block,0,stream>>>(s->deviceState,dt,directory);
    else
        clearPoissonThermalPoolKernel<false><<<grid,block,0,stream>>>(s->deviceState,dt,directory);
}

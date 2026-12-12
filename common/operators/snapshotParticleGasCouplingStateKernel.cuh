#pragma once
#if GPU_OPERATOR_THERMAL
#include "../wall/ParticleWallPlaneIndices.cuh"
#endif

__global__ void snapshotParticleGasCouplingStateKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }
#if GPU_OPERATOR_THERMAL
    const auto& model = s.particleNearWall;
    if (model.lift)
    {
        const GpuReal x = finiteOr(s.gradUzY[c],GPU_R(0.0)) - finiteOr(s.gradUyZ[c],GPU_R(0.0));
        const GpuReal y = finiteOr(s.gradUxZ[c],GPU_R(0.0)) - finiteOr(s.gradUzX[c],GPU_R(0.0));
        const GpuReal z = finiteOr(s.gradUyX[c],GPU_R(0.0)) - finiteOr(s.gradUxY[c],GPU_R(0.0));
        s.couplingSpin[c] = {x,y,z,sqrt(x*x+y*y+z*z)};
    }
    const bool gasWall = model.mode || model.dispersion || model.lift;
    const bool lens = s.particleWallHeatTransferEnabled != 0;
    if (gasWall || lens)
        s.particleWallPlanes[c] = particleWallPlaneIndices(s, c, gasWall, lens);
#endif
    const GpuReal temperature = clampMin(finiteOr(s.Tgas[c], s.TgasMin), s.TgasMin);
    s.couplingPrimitive[c] = {
        temperature,
        finiteOr(s.Ux[c], GPU_OPERATOR_R(0.0)),
        finiteOr(s.Uy[c], GPU_OPERATOR_R(0.0)),
        finiteOr(s.Uz[c], GPU_OPERATOR_R(0.0))
    };
    const bool heat = s.solveParticleTemperature && s.particleGasHeatTransferModelId;
#if GPU_OPERATOR_THERMAL
    const bool needConductivity = heat || lens;
#else
    const bool needConductivity = heat;
#endif
    s.couplingTransport[c] = {
        clampMin(finiteOr(s.rho[c], s.rhoMin), s.rhoMin),
        ugkwp::gasCellMolecularViscosityAt(s,c,temperature),
        needConductivity ? molecularGasConductivity(s,c,temperature) : GpuReal(0),
        heat ? ugkwp::gasCellPrandtlOneThird(s,c) : GpuReal(0)
    };
}

__device__ unsigned long long mixSeed(unsigned long long x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

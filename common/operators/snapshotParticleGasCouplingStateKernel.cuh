#pragma once
#include "../wall/ParticleWallPlaneIndices.cuh"

template<bool GasWall>
__global__ void snapshotParticleGasCouplingStateKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }
    if (GasWall && s.particleDynamics.lift)
    {
        const auto& flow=s.particleDynamics.flow;
        const GpuReal x = finiteOr(flow.gradUzY[c],GPU_R(0.0)) - finiteOr(flow.gradUyZ[c],GPU_R(0.0));
        const GpuReal y = finiteOr(flow.gradUxZ[c],GPU_R(0.0)) - finiteOr(flow.gradUzX[c],GPU_R(0.0));
        const GpuReal z = finiteOr(flow.gradUyX[c],GPU_R(0.0)) - finiteOr(flow.gradUxY[c],GPU_R(0.0));
        s.particleDynamics.spin[c] = {x,y,z,sqrt(x*x+y*y+z*z)};
    }
#if GPU_OPERATOR_THERMAL
    const bool lens = s.particleWallHeatTransferEnabled != 0;
#else
    constexpr bool lens = false;
#endif
    if (GasWall || lens)
        s.particleDynamics.wallPlanes[c] = particleWallPlaneIndices(s, c, GasWall, lens);
    const GpuReal temperature = clampMin(finiteOr(s.Tgas[c], s.TgasMin), s.TgasMin);
    s.couplingPrimitive[c] = {
        temperature,
        finiteOr(s.Ux[c], GPU_OPERATOR_R(0.0)),
        finiteOr(s.Uy[c], GPU_OPERATOR_R(0.0)),
        finiteOr(s.Uz[c], GPU_OPERATOR_R(0.0))
    };
    const bool heat = s.solveParticleTemperature && s.particleGasHeatTransferModelId;
    const bool needConductivity = heat || lens;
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

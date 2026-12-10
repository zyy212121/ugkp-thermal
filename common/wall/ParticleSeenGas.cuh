#pragma once

struct ParticleSeenGas
{
    GpuReal T, ux, uy, uz;
};

struct ParticleCellMeanGas
{
    static constexpr bool velocity = false;
    static constexpr bool lift = false;
    static constexpr bool wallScan = false;

    template<bool Drag>
    __device__ static ParticleSeenGas seen(const DeviceState&, int, int, const ParticleSeenGas& gas)
    {
        return gas;
    }

    template<bool Drag, class Hit>
    __device__ static ParticleSeenGas seenAt(const DeviceState&, int, int, const ParticleSeenGas& gas, const Hit&)
    {
        return gas;
    }
};

__device__ __forceinline__ ParticleSeenGas particleCouplingGas(const DeviceState& s, const int c)
{
    return
    {
        GpuReal(clampRange(finiteOr(s.couplingTgasOld[c], s.TgasMin), s.TgasMin, GPU_R(1e30f))),
        GpuReal(finiteOr(s.couplingUxOld[c], GPU_OPERATOR_R(0.0))),
        GpuReal(finiteOr(s.couplingUyOld[c], GPU_OPERATOR_R(0.0))),
        GpuReal(finiteOr(s.couplingUzOld[c], GPU_OPERATOR_R(0.0)))
    };
}

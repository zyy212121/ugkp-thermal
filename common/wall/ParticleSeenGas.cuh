#pragma once

struct ParticleSeenGas
{
    GpuReal T, ux, uy, uz;
    GpuReal sublayerWeight=1;
    bool wallDrag=false;
};

struct ParticleCellMeanGas
{
    static constexpr bool velocity = false;
    static constexpr bool dispersion = false;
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
    const auto cell = s.couplingPrimitive[c];
    return {clampRange(finiteOr(cell.temperature,s.TgasMin),s.TgasMin,GPU_R(1e30f)),
            cell.ux,cell.uy,cell.uz};
}

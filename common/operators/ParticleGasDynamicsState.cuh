#pragma once

struct ParticleGasDynamicsState
{
    int mode = 0, drag = 1, source = 0, dispersion = 0, lift = 0;
    GpuReal dispersionTimeScale = GpuReal(0.15);
    const void* faces = nullptr;
    ugkp::exchange::ParticleGasFlow flow;
    GpuReal* faceProfile = nullptr;
    struct alignas(2*sizeof(GpuReal)) FlightPlane
    {
        GpuReal x,y,z,residual,invNorm2,carrierRate;
    };
    FlightPlane* flightPlanes = nullptr;
    struct HeatLimitTotals
    {
        unsigned long long cellSteps;
        double deferredRequest;
    };
    HeatLimitTotals* heatLimitTotals = nullptr;
    static constexpr int exchangeFields = 4;
    GpuReal* exchangeScratch = nullptr;
    double* eddyClock = nullptr;
    GpuReal* eddySample = nullptr;

    __device__ __forceinline__ void invalidateEddySample(int slot) const
    {
        if (eddySample) eddySample[slot]=GpuReal(0);
    }

    struct alignas(4*sizeof(GpuReal)) CellSpin { GpuReal x, y, z, magnitude; };
    CellSpin* spin = nullptr;
    double2* cellEddy = nullptr;
    double* compactEddyClock = nullptr;
    unsigned long long* injectionSerial = nullptr;
    int2* wallPlanes = nullptr;
};

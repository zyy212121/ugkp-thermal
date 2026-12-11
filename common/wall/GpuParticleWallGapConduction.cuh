#pragma once
#include "../GpuParticleThermalCarry.H"
#include "ContactLedger.cuh"

constexpr GpuReal particleWallLensRatio = GpuReal(1.4);

__device__ GpuReal particleWallLensConductanceDevice
(
    const GpuReal radius,
    const GpuReal gap,
    const GpuReal minimumGap,
    const GpuReal conductivity
)
{
    const GpuReal centre = radius + gap;
    if (centre >= particleWallLensRatio*radius) return GpuReal(0);
    const GpuReal annulus = (particleWallLensRatio*particleWallLensRatio - GpuReal(1))*radius*radius;
    const GpuReal outerGap = annulus/(centre + sqrt(centre*centre - annulus));
    const GpuReal innerGap = fmax(gap, minimumGap);
    if (outerGap <= innerGap) return GpuReal(0);
    return GpuReal(2)*GpuReal(OfPi)*conductivity*(innerGap - outerGap + centre*log(outerGap/innerGap));
}

struct ParticleWallLensCandidate
{
    int face;
    GpuReal gap;
};

__device__ ParticleWallLensCandidate nearestParticleWallLensDevice(const DeviceState& s, const int i)
{
    ParticleWallLensCandidate best{-1, GpuReal(0)};
    if (s.pStatus[i] == 0 || s.pStuck[i] != Foam::gpuThermal::particleWallMobile) return best;
    const int c = s.pCellId[i];
    if (c < 0 || c >= s.nCells) return best;
    const GPU_OPERATOR_GEOMETRY x = s.px[i];
    const GPU_OPERATOR_GEOMETRY y = s.py[i];
    const GPU_OPERATOR_GEOMETRY z = s.pz[i];
    const GpuReal reach = (particleWallLensRatio - GpuReal(1))*GpuReal(0.5)*GpuReal(s.pd[i]);
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    for (int k = 0; k < count; ++k)
    {
        const int plane = start + k;
        if (s.cellFaceKind[plane] != ParticleFaceKinds::contact) continue;
        const GpuReal gap = fmax(-GpuReal(facePlaneDistance(s, plane, x, y, z)), GpuReal(0));
        if (gap < reach && (best.face < 0 || gap < best.gap)) best = {s.cellFaceId[plane], gap};
    }
    return best;
}

template<bool conservativelyAccounted>
__device__ __noinline__ GpuReal particleWallLensHeatDevice
(
    DeviceState& s,
    const int i,
    const int face,
    const GpuReal gap,
    const GpuReal dt,
    const GpuReal wallTemperature
)
{
    const int c = s.pCellId[i];
    const GpuReal radius = GpuReal(0.5)*GpuReal(s.pd[i]);
    const GpuReal minimumGap = GpuReal(s.couplingGasViscosity[c])
       *sqrt(GpuReal(OfPi)/(GpuReal(2)*GpuReal(s.p[c])*GpuReal(s.rho[c])));
    const GpuReal conductance = GpuReal(s.particleWallContactAreaScale[face])
       *particleWallLensConductanceDevice(radius, gap, minimumGap, GpuReal(s.couplingGasConductivity[c]));
    if (!(conductance > GpuReal(0))) return GpuReal(0);
    const GpuReal physicalMass = ugkwp::ParticleMaterial{s.rhoSolid}.sphereMass(s.pd[i]);
    const auto caloric = particleCaloricDevice(s, i);
    const GpuReal particleTemperature = GpuReal(s.pT[i]);
    const GpuReal span = wallTemperature - particleTemperature;
    if (span == GpuReal(0)) return GpuReal(0);
    const GpuReal equilibriumHeat = GpuReal(caloric.enthalpyIncrement(particleTemperature, span));
    const GpuReal transfer = -expm1(-conductance*dt*span/(physicalMass*equilibriumHeat));
    using Storage = typename std::decay<decltype(s.pT[i])>::type;
    ugkwp::ParticleThermalCarry<Storage> state{s.pT[i],readParticleHeatRemainder(s,i)};
    const auto publication = ugkwp::publishParticleThermalHeat
        (state, equilibriumHeat*transfer, Storage(s.TpMin), Storage(s.TpMax), caloric);
    if (!publication.valid)
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics, makeRecord(Code::InvalidPhysicalState, 33001, 33, 0,
            EntityKind::Particle, i, -1, conductance*dt, gap, 0, Quantity::InternalEnergy));
        return GpuReal(0);
    }
    s.pT[i] = state.temperature;
    storeParticleHeatRemainder(s,i,state.specificEnthalpyResidual);
    const GpuReal booked = -GpuReal(s.pm[i])*GpuReal(publication.acceptedSpecificHeat);
    if constexpr (conservativelyAccounted)
    {
        ugkp::gpu::addContactLedger(s.particleWallReflectedEnergy, s.nFaces, face, booked);
        ugkp::gpu::recordContactOutput<true>(s.wallEnergy, face, booked);
    }
    else
        atomicAddParticleWallEnergyByFace<true>(s, s.particleWallReflectedEnergy, face, booked);
    return booked;
}

__global__ void accumulateParticleWallLensAreaKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int n = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x)
    {
        const auto lens = nearestParticleWallLensDevice(s, i);
        if (lens.face < 0) continue;
        const GpuReal radius = GpuReal(0.5)*GpuReal(s.pd[i]);
        atomicAdd
        (
            &s.particleWallRepresentedContactArea[lens.face],
            Foam::gpuThermal::representedDepositionContactArea
                (s.rhoSolid, s.pd[i], GpuReal(OfPi)*radius*radius, s.pm[i])
        );
    }
}

__global__ void registerParticleWallLensKernel(DeviceState* sp, const GpuTime requestedDt)
{
    DeviceState& s = *sp;
    const auto dt = ugkwp::particleResidentStepDt(s, requestedDt);
    const int n = clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += blockDim.x*gridDim.x)
    {
        const auto lens = nearestParticleWallLensDevice(s, i);
        if (lens.face < 0) continue;
        auto& work = s.particleSolidContact;
        const int row = work.rowForFace ? work.rowForFace[lens.face] : -1;
        if (row >= 0)
        {
            stageContactParcel(work, row, i, lens.face, lens.gap);
            continue;
        }
        (void)particleWallLensHeatDevice<false>
            (s, i, lens.face, lens.gap, GpuReal(dt), GpuReal(ugkwp::particleWallTemperature(s, lens.face)));
    }
}

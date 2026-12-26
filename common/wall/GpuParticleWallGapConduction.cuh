#pragma once
#include "ParticleWallPlaneIndices.cuh"
#include "../GpuParticleThermalCarry.H"
#include "ContactLedger.cuh"
#include "../ParticleWallCoverage.H"
#include "ParticleSpreadEligibility.H"

constexpr GpuReal particleWallLensRatio = GpuReal(ugkp::spreadLensRatio);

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

template<bool trackRejection>
__device__ ParticleWallLensCandidate nearestParticleWallLensDevice(DeviceState& s, const int i)
{
    ParticleWallLensCandidate best{-1, GpuReal(0)};
    if (s.pStatus[i] == 0 || s.pStuck[i] != Foam::gpuThermal::particleWallMobile) return best;
    const int c = s.pCellId[i];
    if (c < 0 || c >= s.nCells) return best;
    const int wall = s.particleDynamics.wallPlanes[c].y;
    if (wall == noParticleWallPlane)
    {
        if constexpr (trackRejection)
            if (s.pStuckFaceId[i] < ugkp::spreadEligibleFace) s.pStuckFaceId[i] = ugkp::spreadEligibleFace;
        return best;
    }
    const GPU_OPERATOR_GEOMETRY x = s.px[i];
    const GPU_OPERATOR_GEOMETRY y = s.py[i];
    const GPU_OPERATOR_GEOMETRY z = s.pz[i];
    const GpuReal reach = (particleWallLensRatio - GpuReal(1))*GpuReal(0.5)*GpuReal(s.pd[i]);
    const int marker = trackRejection ? s.pStuckFaceId[i] : ugkp::spreadEligibleFace;
    int next = ugkp::spreadEligibleFace;
    const int start = wall == multipleParticleWallPlanes ? s.cellPlaneStart[c] : wall;
    const int count = wall == multipleParticleWallPlanes ? s.cellPlaneCount[c] : 1;
    for (int k = 0; k < count; ++k)
    {
        const int plane = start + k;
        if (s.cellFaceKind[plane] != ParticleFaceKinds::contact) continue;
        const GpuReal gap = fmax(-GpuReal(facePlaneDistance(s, plane, x, y, z)), GpuReal(0));
        if (!(gap < reach)) continue;
        const int face = s.cellFaceId[plane];
        if (best.face < 0 || gap < best.gap) best = {face, gap};
        if constexpr (trackRejection)
            if (marker < ugkp::spreadEligibleFace && ugkp::sameSpreadWall(s, marker, face))
                next = ugkp::spreadBlockedFace(face);
    }
    if constexpr (trackRejection)
        if (marker < ugkp::spreadEligibleFace && next != marker) s.pStuckFaceId[i] = next;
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
    const GpuReal contactTemperature
)
{
    const int c = s.pCellId[i];
    const GpuReal radius = GpuReal(0.5)*GpuReal(s.pd[i]);
    const GpuReal minimumGap = GpuReal(s.couplingTransport[c].viscosity)
       *sqrt(GpuReal(OfPi)/(GpuReal(2)*GpuReal(s.p[c])*GpuReal(s.rho[c])));
    const GpuReal scale = ugkp::wallLensAreaScale(
        s.particleWallOccupiedContactArea[face], s.particleWallLensArea[face], GpuReal(s.magSf[face]));
    GpuReal conductance = scale
       *particleWallLensConductanceDevice(radius, gap, minimumGap, GpuReal(s.couplingTransport[c].conductivity));
    if (!(conductance > GpuReal(0))) return GpuReal(0);
    const GpuReal physicalMass = ugkwp::ParticleMaterial{s.rhoSolid}.sphereMass(s.pd[i]);
    const auto& work=s.particleSolidContact;
    const auto& port=work.port;
    const int row=port.groups ? work.rowForFace[face] : -1;
    GpuReal wallTemperature=contactTemperature;
    if constexpr (conservativelyAccounted)
    {
        // Preserve the last interface-to-cell jump while the pending heat
        // updates the owner's temperature between solid solves.
        if(row>=0){
            const int owner=port.owners[port.boundaryFaces[row]];
            wallTemperature=GpuReal(ugkwp::particleWallTemperature(s,face))
                +(contactTemperature-port.cellTemperature[owner]);
        }
    }
    if (!(wallTemperature>0) || !std::isfinite(wallTemperature))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,36031,0,1,
            EntityKind::Face,face,0,wallTemperature,contactTemperature));
        return GpuReal(0);
    }
    const GpuReal projected=s.particleWallLensArea[face];
    if(projected>0){
        GpuReal limit=0;
        if(row>=0){
            const int b=port.boundaryFaces[row];
            const int sources=s.wallEnergy.interfaceRowOffsets[row+1]-s.wallEnergy.interfaceRowOffsets[row];
            limit=ugkp::contact::lensConductanceLimit(port.area[b],port.valueDelta[b],
                port.volume[port.owners[b]],port.lensMaterial,dt,port.maxRowsPerOwner,sources);
        }else if(s.particleSurface.effusivity && dt>0){
            // Prescribed moving wall: use the transient thermal response available at this port.
            limit=GpuReal(.25)*GpuReal(s.magSf[face])*s.particleSurface.effusivity[face]
                *sqrt(GpuReal(OfPi)/dt);
        }
        if(limit>0)conductance=fmin(conductance,limit*(GpuReal(OfPi)*radius*radius/projected));
    }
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

__device__ __forceinline__ void accumulateParticleWallLensArea(DeviceState& s, int i)
{
    const auto lens = nearestParticleWallLensDevice<true>(s, i);
    if (lens.face < 0) return;
    const GpuReal radius = GpuReal(0.5)*GpuReal(s.pd[i]);
    GpuReal area=Foam::gpuThermal::representedDepositionContactArea
        (s.rhoSolid, s.pd[i], GpuReal(OfPi)*radius*radius, s.pm[i]);
    const bool leader=combineParticleCell<32>(lens.face,[&](unsigned mask,int other)
    {
        area+=__shfl_sync(mask,area,other);
    });
    if (leader) atomicAdd(s.particleWallLensArea+lens.face,area);
    if (s.coldWallSolidificationEnabled && s.particleSolidContact.rows>0
        && s.particleSolidContact.directoryLevel==1)
    {
        auto& work=s.particleSolidContact;
        const int row=work.rowForFace[lens.face];
        if (row>=0) stageContactParcel<true>(work,row,i,lens.face,lens.gap);
        else
        {
            work.links[i].face=lens.face;
            work.links[i].gap=lens.gap;
            work.parcelIndex[work.parcelIndexCapacity-1-reserveContactParcel(&work.directLensCount)]=i;
        }
    }
}

template<bool Staged>
__global__ void registerParticleWallLensKernel(DeviceState* sp, const GpuTime requestedDt)
{
    DeviceState& s = *sp;
    const auto dt = ugkwp::particleResidentStepDt(s, requestedDt);
    auto& work=s.particleSolidContact;
    const int n = Staged ? work.directLensCount : clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    for (int k = blockIdx.x*blockDim.x + threadIdx.x; k < n; k += blockDim.x*gridDim.x)
    {
        const int i=Staged ? work.parcelIndex[work.parcelIndexCapacity-1-k] : k;
        ParticleWallLensCandidate lens;
        if constexpr (Staged) lens={work.links[i].face,work.links[i].gap};
        else
        {
            lens=nearestParticleWallLensDevice<false>(s,i);
            if (lens.face<0) continue;
            const int row=work.rows ? work.rowForFace[lens.face] : -1;
            if (row>=0)
            {
                stageContactParcel<true>(work,row,i,lens.face,lens.gap);
                continue;
            }
        }
        (void)particleWallLensHeatDevice<false>
            (s, i, lens.face, lens.gap, GpuReal(dt), GpuReal(ugkwp::particleWallTemperature(s, lens.face)));
    }
}

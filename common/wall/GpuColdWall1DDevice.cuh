#include "GpuOwnerWallHeat.H"
#include "GpuPrecisionTypes.H"
#include "GpuParticleCellReduction.cuh"
#include "GpuColdWallThermalCarry.cuh"
#include "GpuColdWall1DAlgebra.cuh"
#include "ContactLedger.cuh"
#include "GpuColdWall1DGasOnly.cuh"
#include "GpuPrecisionTypes.H"
#ifndef GPU_THERMAL_GPU_COLD_WALL_1D_DEVICE_CUH
#define GPU_THERMAL_GPU_COLD_WALL_1D_DEVICE_CUH








template<bool conservativelyAccounted=false>
__device__ bool advanceColdWall1DThermalGroup
(
    DeviceState& s,
    const int particleI,
    const int lane,
    const unsigned int mask,
    const GpuReal physicalVolumeM3,
    const GpuReal physicalMassKg,
    const GpuReal maximumAreaM2,
    const GpuReal intrinsicContactAreaM2,
    const GpuTime contactDurationS,
    const GpuReal peakTimeFraction,
    const GpuTime deltaTSeconds,
    const GpuReal wallTemperatureK,
    const GpuReal wallEffusivity,
    const GpuReal thermalAreaFactor,
    const GpuReal gasTemperatureK,
    const GpuReal gasConductanceWK,
    GpuReal& meanTemperatureK,
    GpuReal& frozenFootprintAreaM2,
    GpuReal& wallEnergyJ,
    const GpuTime gasExchangeDurationS = -1.0,
    const GpuReal wallTemperatureLow = GpuReal(0),
    const GpuReal representedMassKg = GpuReal(0),
    const GpuReal ownerHalfResistance = GpuReal(0)
)
{
#include "GpuColdWall1DAdvance.inl"
}

#ifndef GPU_COLD_WALL_1D_ALGEBRA_ONLY

template<bool conservativelyAccounted>
__device__ inline GpuReal coldWallParcelAtWall(DeviceState& s,int i,int faceI,int lane,
    unsigned mask,GpuTime dt,GpuReal wallTemperature,GpuReal wallLow=GpuReal(0))
{
#include "GpuColdWall1DInputs.inl"
    GpuReal ownerHalfResistance=0;
#ifdef UGKP_COUPLED_PARTICLE_SOLID_PORT
    if constexpr(conservativelyAccounted)
    {
        const auto& work=s.particleSolidContact;
        const auto& port=work.port;
        if(port.groups && s.coldWallSolidificationParameters.wallTransientResistance)
        {
            const int row=work.rowForFace[faceI];
            const int boundary=port.boundaryFaces[row];
            const GpuReal k=port.interfaceProperties[row].conductivity;
            ownerHalfResistance=GpuReal(1)/(port.valueDelta[boundary]*k);
            if(!(ownerHalfResistance>0 && std::isfinite(ownerHalfResistance)))
                return std::numeric_limits<GpuReal>::quiet_NaN();
        }
    }
#endif
    const bool valid = advanceColdWall1DThermalGroup<conservativelyAccounted>
    (
        s,
        i,
        lane,
        mask,
        physicalVolume,
        physicalMass,
        maximumArea,
        intrinsicArea,
        duration,
        peakTimeFraction,
        activeDt,
        wallTemperature,
        wallEffusivity,
        s.particleWallContactAreaScale[faceI],
        gasTemperatureK,
        gasConductanceWK,
        meanTemperature,
        frozenArea,
        wallEnergy,
        dt,wallLow,s.pm[i],ownerHalfResistance
    );
    if (!valid)
    {
        asm("trap;");
    }
    const GpuReal booked=conservativelyAccounted ? wallEnergy : parcelMultiplicity*wallEnergy;
    if (lane == 0)
    {
        s.pT[i]=meanTemperature;
        auto* ledger=finiteContact?s.particleWallReflectedEnergy:s.particleWallDepositedEnergy;
        if constexpr(conservativelyAccounted){
            ugkp::gpu::addContactLedger(ledger,s.nFaces,faceI,booked);
#ifdef UGKP_COUPLED_PARTICLE_SOLID_PORT
            if(finiteContact)ugkp::gpu::recordContactOutput<false>(s.wallEnergy,faceI,booked);
#endif
        }
        else atomicAddParticleWallEnergyByFace(s,ledger,faceI,booked);
    }
    return booked;
}

__device__ __forceinline__ int reserveContactParcel(int* count)
{
    const unsigned active=__activemask();
    const int lane=threadIdx.x&31,first=__ffs(active)-1;
    int base=0;
    if(lane==first)base=atomicAdd(count,__popc(active));
    return __shfl_sync(active,base,first)+__popc(active&((1u<<lane)-1u));
}

template<bool Lens>
__device__ void stageContactParcel(ugkp::gpu::ParticleSolidContactWorkspace& work,int row,int i,int face,
    GpuReal gap)
{
    auto& link=work.links[i];
    link.face=face;
    link.gap=gap;
    if(work.explicitFlat){
        const int k=reserveContactParcel(Lens?&work.stagedCount:&work.coldCount);
        work.parcelIndex[Lens?k:work.parcelIndexCapacity-1-k]=i;
        if(particleGroupLeader(row))atomicExch(work.heads+row,face);
    }else if(work.directoryLevel==1){
        const int rank=atomicAdd(work.rowCount+row,1);
        work.staged[reserveContactParcel(&work.stagedCount)]={i,rank};
    }else link.next=atomicExch(work.heads+row,i);
}

__global__ void relaxColdWall1DParticlesToResidentGasKernel
(
    DeviceState* sp,
    const GpuTime requestedDt
)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    DeviceState& s = *sp;
    if ((blockDim.x & 7) != 0)
    {
        asm("trap;");
    }
    const int lane = threadIdx.x & 7;
    const int groupsPerBlock = blockDim.x/8;
    const int groupInBlock = threadIdx.x/8;
    const int groupStride = gridDim.x*groupsPerBlock;
    const unsigned int mask = 0xffu << ((threadIdx.x & 31)/8*8);
    const int nWallBound = Foam::gpuWall::wallBoundDirectoryCount(s);
    for
    (
        int entry = blockIdx.x*groupsPerBlock + groupInBlock;
        entry < nWallBound;
        entry += groupStride
    )
    {
        const int i = Foam::gpuWall::wallBoundDirectoryParticle(s, entry);
        int active = i >= 0 && i < s.particleCapacity;
        active = active
          && s.pStatus[i] != 0
          && s.pStuck[i] != Foam::gpuThermal::particleWallMobile
          && s.particleWallHeatTransferEnabled != 0;
        const int faceI = active ? s.pStuckFaceId[i] : -1;
        active = active
          && faceI >= 0
          && faceI < s.nFaces
          && s.particleStuckCandidateMask[faceI]
             == Foam::gpuThermal::particleWallSolidifyingDeposition;
        if (!__all_sync(mask, active))
        {
            continue;
        }
#ifdef GPU_PAIRED_PARTICLE_HEAT
        __syncwarp(mask);
        if(lane==0)publishPairedParticleGasHeat(s,i,dt);
        __syncwarp(mask);
#endif
#ifdef UGKP_COUPLED_PARTICLE_SOLID_PORT
        if(s.particleSolidContact.rowForFace){
            const int row=s.particleSolidContact.rowForFace[faceI];
            if(row>=0){
                if(lane==0)stageContactParcel<false>(s.particleSolidContact,row,i,faceI,GpuReal(0));
                continue;
            }
        }
#endif
        (void)coldWallParcelAtWall<false>(s,i,faceI,lane,mask,dt,
            ugkwp::particleWallTemperature(s,faceI));
    }
}

#endif

#endif

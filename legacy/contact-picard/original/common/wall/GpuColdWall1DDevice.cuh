#include "GpuPrecisionTypes.H"
#include "GpuColdWallThermalCarry.cuh"
#include "GpuColdWall1DAlgebra.cuh"
#include "ContactLedger.cuh"
#include "GpuColdWall1DGasOnly.cuh"
#include "GpuPrecisionTypes.H"
#ifndef GPU_THERMAL_GPU_COLD_WALL_1D_DEVICE_CUH
#define GPU_THERMAL_GPU_COLD_WALL_1D_DEVICE_CUH








template<bool publish=true,bool conservativelyAccounted=false>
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
    GpuReal* const publishCache = nullptr
)
{
#include "GpuColdWall1DAdvance.inl"
}

#ifndef GPU_COLD_WALL_1D_ALGEBRA_ONLY

template<bool publish,bool conservativelyAccounted>
__device__ inline GpuReal coldWallParcelAtWall(DeviceState& s,int i,int faceI,int lane,
    unsigned mask,GpuTime dt,GpuReal wallTemperature,GpuReal incidentTemperature,GpuReal wallLow=GpuReal(0),
    GpuReal* publishCache=nullptr)
{
#include "GpuColdWall1DInputs.inl"
    const bool valid = advanceColdWall1DThermalGroup<publish,conservativelyAccounted>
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
        efficiency*s.particleWallContactAreaScale[faceI],
        gasTemperatureK,
        gasConductanceWK,
        meanTemperature,
        frozenArea,
        wallEnergy,
        dt,wallLow,s.pm[i],publishCache
    );
    if (!valid)
    {
        asm("trap;");
    }
    const GpuReal booked=conservativelyAccounted ? wallEnergy : parcelMultiplicity*wallEnergy;
    if (publish && lane == 0)
    {
        s.pT[i]=meanTemperature;
        auto* ledger=finiteContact?s.particleWallReflectedEnergy:s.particleWallDepositedEnergy;
        if constexpr(conservativelyAccounted)ugkp::gpu::addContactLedger(ledger,s.nFaces,faceI,booked);
        else atomicAddParticleWallEnergyByFace(s,ledger,faceI,booked);
    }
    return booked;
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
        const GpuReal incident=s.pT[i];
#ifdef GPU_PAIRED_PARTICLE_HEAT
        __syncwarp(mask);
        if(lane==0)publishPairedParticleGasHeat(s,i,dt);
        __syncwarp(mask);
#endif
#ifdef UGKP_COUPLED_PARTICLE_SOLID_PORT
        if(s.particleSolidContact.rowForFace){
            const int row=s.particleSolidContact.rowForFace[faceI];
            if(row>=0){
                if(lane==0){
                    auto& work=s.particleSolidContact;
                    auto& link=work.links[i];
                    link.incidentTemperature=incident;
                    if(work.directoryLevel==1){
                        const int rank=atomicAdd(work.rowCount+row,1);
                        const unsigned leaders=__activemask();
                        const int warpLane=threadIdx.x&31;
                        const int first=__ffs(leaders)-1;
                        int base=0;
                        if(warpLane==first)base=atomicAdd(work.stagedCount,__popc(leaders));
                        base=__shfl_sync(leaders,base,first);
                        work.staged[base+__popc(leaders&((1u<<warpLane)-1u))]={i,rank};
                    }else link.next=atomicExch(work.heads+row,i);
                }
                continue;
            }
        }
#endif
        (void)coldWallParcelAtWall<true,false>(s,i,faceI,lane,mask,dt,
            ugkwp::particleWallTemperature(s,faceI),incident);
    }
}

#endif

#endif

#pragma once

#include "gpu/ParticleRadiationResponse.H"
#include "GpuParticleThermalCarry.H"
#include "wall/GpuColdWallThermalCarry.cuh"

__device__ ugkp::gpu::ParticleRadiationColdProfiles residentRadiationColdProfiles(const DeviceState& state)
{
    return {state.nFaces,state.pStuckFaceId,state.particleStuckCandidateMask,state.pColdHandle,
        state.pColdNodeSpecificEnthalpy,
        ugkwp::coldWallCarryCaloric(state.coldWallSolidificationParameters),Foam::gpuWall::coldProfileRemainders(state)};
}

__device__ ugkp::gpu::ColdRadiationSample publishColdRadiationHeat
(
    DeviceState& state,int particle,ugkp::gpu::ColdRadiationProfile profile,
    GpuReal bound,bool heating,GpuReal fraction,const ugkwp::ParticleCaloric& law
)
{
    using namespace ugkp::gpu;
    const auto sample=sampleColdRadiationProfile(profile,bound,heating,fraction,law,const_cast<GpuReal*>(profile.enthalpy));
    if(sample.valid){
        state.pT[particle]=sample.temperature;
        if constexpr(sizeof(GpuReal)==sizeof(float))
            Foam::gpuWall::setColdProfileRemainder(state,particle,sample.carry);
    }
    return sample;
}

__device__ void invalidRadiationProfile(DeviceState& state,int particle,GpuReal value)
{
    using namespace ugkp::diagnostics;
    recordFatal(state.diagnostics,makeRecord(Code::InvalidPhysicalState,30911,0,0,
        EntityKind::Particle,particle,-1,value));
}

__global__ void prepareResidentRadiationHeat(DeviceState* sp,const GpuReal* heat,
    Foam::gpuThermal::RadiationAffineTemperatureUpdate* requests)
{
    auto& state=*sp;
    if (ugkp::diagnostics::hasFatal(state.diagnostics)) return;
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if (cell>=state.nCells) return;
    const GpuReal value=heat[cell];
    requests[cell]={value,GpuReal(0)};
    if (!std::isfinite(value))
    {
        using namespace ugkp::diagnostics;
        recordFatal(state.diagnostics,makeRecord(Code::NonFinite,30910,0,0,EntityKind::Cell,cell,-1,value));
    }
}

__global__ void radiationEnthalpyCapacityKernel
(DeviceState* sp,const Foam::gpuThermal::RadiationAffineTemperatureUpdate* requests)
{
    using namespace ugkp::gpu;
    auto& state=*sp;
    if (ugkp::diagnostics::hasFatal(state.diagnostics)) return;
    const auto cold=residentRadiationColdProfiles(state);
    const ugkwp::ParticleCaloric liquid;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<*state.particleCountDevice; i+=blockDim.x*gridDim.x)
    {
        const auto wallState=state.pStuck[i];
        if (!radiationParticleEligible(state.pStatus[i],wallState)) continue;
        const int cell=state.pCellId[i];
        const bool heating=requests[cell].scale>=0;
        const auto profile=cold.profile(i,wallState);
        const GpuReal capacity=profile.nodes
            ? coldProfileSpecificCapacity(profile,
                cold.caloric.enthalpy(heating?state.TpMax:state.TpMin),heating)
            : coldProfileCapacityToBound(liquid.enthalpy(state.pT[i]),
                liquid.enthalpy(heating?state.TpMax:state.TpMin),heating,readParticleHeatRemainder(state,i));
        if (!std::isfinite(capacity))
        {
            invalidRadiationProfile(state,i,capacity);
            return;
        }
        atomicAdd(state.radiationMobileMass+cell,state.pm[i]*std::abs(capacity));
    }
}

__global__ void radiationEnthalpyApplyKernel
(
    DeviceState* sp,const Foam::gpuThermal::RadiationAffineTemperatureUpdate* requests,
    const GpuReal* publicationFraction
)
{
    using namespace ugkp::gpu;
    auto& state=*sp;
    if (ugkp::diagnostics::hasFatal(state.diagnostics)) return;
    const auto cold=residentRadiationColdProfiles(state);
    const ugkwp::ParticleCaloric liquid;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<*state.particleCountDevice; i+=blockDim.x*gridDim.x)
    {
        const auto wallState=state.pStuck[i];
        if (!radiationParticleEligible(state.pStatus[i],wallState)) continue;
        const int cell=state.pCellId[i];
        const GpuReal heat=requests[cell].scale;
        const GpuReal capacity=state.radiationMobileMass[cell];
        const GpuReal fraction=publicationFraction?publicationFraction[cell]
            :(capacity>0?fmin(GpuReal(1),std::abs(heat)/capacity):GpuReal(0));
        if (fraction==0) continue;
        const bool heating=heat>=0;
        const auto profile=cold.profile(i,wallState);
        GpuReal accepted=0;
        if (profile.nodes)
        {
            const auto sample=publishColdRadiationHeat(state,i,profile,
                cold.caloric.enthalpy(heating?state.TpMax:state.TpMin),heating,fraction,cold.caloric);
            if (!sample.valid)
            {
                invalidRadiationProfile(state,i,heat);
                return;
            }
            accepted=sample.heat;
        }
        else
        {
            const GpuReal carry=readParticleHeatRemainder(state,i);
            ugkwp::ParticleThermalCarry<GpuReal> candidate{state.pT[i],carry};
            const GpuReal delta=coldProfileCapacityToBound(liquid.enthalpy(candidate.temperature),
                liquid.enthalpy(heating?state.TpMax:state.TpMin),heating,carry);
            const auto bounds=radiationPublicationBounds(candidate,state.TpMin,state.TpMax,liquid);
            const auto result=ugkwp::publishParticleThermalHeat(candidate,fraction*delta,bounds.minimum,bounds.maximum,liquid);
            if (!result.valid)
            {
                invalidRadiationProfile(state,i,heat);
                return;
            }
            state.pT[i]=candidate.temperature;
            storeParticleHeatRemainder(state,i,candidate.specificEnthalpyResidual);
            accepted=result.acceptedSpecificHeat;
        }
        // Compensate the product and the rounding of the actual, serialized
        // atomic addition. Particle temperatures and node enthalpies stay native.
        const GpuReal mass=state.pm[i];
        const GpuReal product=mass*accepted;
        const GpuReal previous=atomicAdd(state.radiationMobileTemperatureMass+cell,product);
        const GpuReal sum=previous+product;
        const GpuReal roundoff=std::abs(previous)>=std::abs(product)
            ? (previous-sum)+product : (product-sum)+previous;
        const GpuReal low=std::fma(mass,accepted,-product)+roundoff;
        if (low!=GpuReal(0))
            atomicAdd(state.radiationMobileTemperatureMass+state.nCells+cell,low);
    }
}

__global__ void finishRadiationPublishedHeat(int cells,GpuReal* energy)
{
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if (cell<cells) energy[cell]+=energy[cells+cell];
}

// The second half of the cell field holds only the published-energy roundoff.
// A separate kernel orders all particle additions before publishing their sum.
static void publishResidentRadiationEnthalpy
(
    DeviceState* state,const GpuReal* publicationFraction,cudaStream_t stream
)
{
    const int width=state->reductionBlockThreads;
    radiationEnthalpyApplyKernel<<<state->particleWorkGrid,state->particleBlockThreads,0,stream>>>
        (state->deviceState,state->particleRadiationAffineUpdate,publicationFraction);
    finishRadiationPublishedHeat<<<(state->nCells+width-1)/width,width,0,stream>>>
        (state->nCells,state->radiationMobileTemperatureMass);
}

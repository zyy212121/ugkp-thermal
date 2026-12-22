#pragma once
#include "wall/ParticleWallFaceInteraction.H"

__device__ __noinline__ void recordPoolConstraint(DeviceState& s,int i,
    ugkp::contact::Velocity candidate,ugkp::contact::Velocity wall,GpuReal specificHeatGain)
{
    const double mass=s.pm[i];
    const int offset=DeviceState::heldOffset;
    double x=mass*(double(candidate.x)-wall.x);
    double y=mass*(double(candidate.y)-wall.y);
    double z=mass*(double(candidate.z)-wall.z);
    double work=-(x*wall.x+y*wall.y+z*wall.z);
    double heat=mass*specificHeatGain;
    if(wall.norm2()>0){
        auto* carry=s.rejectedImpactTotals+DeviceState::carryOffset;
        if(wall.x)atomicAdd(carry,mass*wall.x);
        if(wall.y)atomicAdd(carry+1,mass*wall.y);
        if(wall.z)atomicAdd(carry+2,mass*wall.z);
        atomicAdd(carry+3,.5*mass*wall.norm2());
    }
    if(x==0 && y==0 && z==0 && heat==0)return;
    const bool leader=combineParticleCell<32>(offset,[&](unsigned mask,int other){
        x+=__shfl_sync(mask,x,other);
        y+=__shfl_sync(mask,y,other);
        z+=__shfl_sync(mask,z,other);
        heat+=__shfl_sync(mask,heat,other);
        work+=__shfl_sync(mask,work,other);
    });
    if(leader){
        auto* q=s.rejectedImpactTotals+offset;
        if(x)atomicAdd(q,x);
        if(y)atomicAdd(q+1,y);
        if(z)atomicAdd(q+2,z);
        if(heat)atomicAdd(q+3,heat);
        if(work)atomicAdd(q+4,work);
    }
}

__device__ __forceinline__ void heatConstrainedParticle(DeviceState& s,int i,bool cold,GpuReal heat)
{
    if(heat==0)return;
    if(cold){
        addColdWallProfileHeat(s,i,heat);
        s.pT[i]=particleEffectiveTemperatureDevice(s,i);
        return;
    }
    ugkwp::ParticleThermalCarry<GpuReal> state{s.pT[i],readParticleHeatRemainder(s,i)};
    const auto publication=ugkwp::publishParticleThermalHeatImpl<false>(
        state,heat,GpuReal(0),GpuReal(GPU_REAL_MAX),particleCaloricDevice(s,i));
    if(!publication.valid){invalidColdContact(s,i,heat);return;}
    s.pT[i]=state.temperature;
    storeParticleHeatRemainder(s,i,state.specificEnthalpyResidual);
}

__device__ void finalizeOneThermalizedStuckParticle
(
    DeviceState& s,
    const int i,
    const GPU_OPERATOR_REAL candidateUx,
    const GPU_OPERATOR_REAL candidateUy,
    const GPU_OPERATOR_REAL candidateUz
)
{
    const int faceI = s.pStuckFaceId[i];
    if
    (
        faceI < s.nInternalFaces
     || faceI >= s.nFaces
    )
    {
        asm("trap;");
    }
    const bool finiteContact =
        s.pStuck[i] == Foam::gpuThermal::particleWallTransientRebound
     || s.pStuck[i] == Foam::gpuThermal::particleWallTransientDeposit;
    const auto model=particleWallFaceInteraction(s,faceI);
    const bool cold1D=model==Foam::gpuThermal::particleWallSolidifyingDeposition;
    const ContactWallVelocity support(s,faceI);
    const ugkp::contact::Velocity wall{support.x,support.y,support.z};
    const ugkp::contact::Velocity candidate{candidateUx,candidateUy,candidateUz};
    const GpuReal heat=GpuReal(.5)*candidate.minus(wall).norm2();
    if(!std::isfinite(heat)){
        invalidColdContact(s,i,heat);
        return;
    }
    recordPoolConstraint(s,i,candidate,wall,heat);
    s.pTheta[i]=0;
    heatConstrainedParticle(s,i,cold1D,heat);
    s.pux[i]=s.puy[i]=s.puz[i]=0;
    if(!finiteContact)s.puxOld[i]=s.puyOld[i]=s.puzOld[i]=0;
    s.pStatus[i] = 1;
}

#pragma once
#include "wall/ParticleWallFaceInteraction.H"

__device__ __noinline__ void recordPoolConstraint(DeviceState& s,int i,bool released,
    ugkp::contact::Velocity candidate,ugkp::contact::Velocity wall,ugkp::contact::Constraint result)
{
    const double mass=s.pm[i];
    const int offset=released ? DeviceState::releasedOffset : DeviceState::heldOffset;
    double x=mass*(double(candidate.x)-result.velocity.x);
    double y=mass*(double(candidate.y)-result.velocity.y);
    double z=mass*(double(candidate.z)-result.velocity.z);
    double work=-(x*wall.x+y*wall.y+z*wall.z);
    double heat=mass*result.heat;
    if(!released && wall.norm2()>0){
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
    const GPU_OPERATOR_REAL candidateUz,
    const GPU_OPERATOR_REAL poolMeanUx,
    const GPU_OPERATOR_REAL poolMeanUy,
    const GPU_OPERATOR_REAL poolMeanUz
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
    bool released=false;
    ugkp::contact::Velocity trial{};
    if(s.particleWallAdhesionDetachment){
        const Foam::gpuThermal::CapillaryDetachmentState capillary =
            Foam::gpuThermal::evaluateCapillaryDetachmentState
            (
                ugkwp::ParticleMaterial{s.rhoSolid},
                s.pT[i],
                s.pd[i],
                s.particleWallInverseAdhesionEfficiency,
                s.particleWallContactAngleCosine
            );
        const GPU_OPERATOR_REAL fluctuationUx = candidateUx - poolMeanUx;
        const GPU_OPERATOR_REAL fluctuationUy = candidateUy - poolMeanUy;
        const GPU_OPERATOR_REAL fluctuationUz = candidateUz - poolMeanUz;
        const GPU_OPERATOR_REAL sampledSpecificEnergy =
            GPU_OPERATOR_R(0.5)*sqr3(fluctuationUx, fluctuationUy, fluctuationUz);
        const GPU_OPERATOR_TIME contactAge = finiteContact ? GPU_CONTACT_AGE(s, i) : GPU_CONTACT_TIME_ZERO;
        const GPU_OPERATOR_REAL storedArea = static_cast<GPU_OPERATOR_REAL>(s.pDepositionArea[i]);
        GPU_OPERATOR_REAL intactArea = storedArea;
        if (finiteContact)
        {
            const GPU_OPERATOR_TIME duration = static_cast<GPU_OPERATOR_TIME>(s.pContactDuration[i]);
            const GPU_OPERATOR_REAL maximumArea = static_cast<GPU_OPERATOR_REAL>(s.pContactMaximumArea[i]);
            const GPU_OPERATOR_REAL peakTimeFraction =
                static_cast<GPU_OPERATOR_REAL>(s.pContactPeakFraction[i]);

            const unsigned char interactionType = model;
            const GPU_OPERATOR_REAL kinematicArea =
                maximumArea*Foam::gpuThermal::normalizedKinematicArea
                (
                    contactAge/duration, peakTimeFraction, maximumArea, s.pd[i],
                    interactionType == Foam::gpuThermal::particleWallSolidifyingDeposition
                );
            const GPU_OPERATOR_REAL frozenArea =
                interactionType
             == Foam::gpuThermal::particleWallSolidifyingDeposition
              ? static_cast<GPU_OPERATOR_REAL>(s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,i)])
              : GPU_OPERATOR_R(0.0);
            intactArea = clampMin(fmax(kinematicArea, frozenArea) - storedArea, GPU_OPERATOR_R(0.0));
        }
        const auto damage = Foam::gpuThermal::applyCapillaryContactDamage
        (
            capillary, intactArea, sampledSpecificEnergy
        );

        if (!capillary.valid || !damage.valid)
        {
            invalidColdContact(s,i,intactArea);
            return;
        }
        if (damage.detached)
        {
            const GPU_OPERATOR_REAL area = s.magSf[faceI];

            const GPU_OPERATOR_REAL fluctuationScale =
                sampledSpecificEnergy > GPU_OPERATOR_R(0.0)
              ? sqrt
                (
                    clampRange
                    (
                        damage.residualSpecificEnergyJkg/sampledSpecificEnergy,
                        GPU_OPERATOR_R(0.0),
                        GPU_OPERATOR_R(1.0)
                    )
                )
              : GPU_OPERATOR_R(0.0);
            const GPU_OPERATOR_REAL outwardNx = s.Sfx[faceI]/area;
            const GPU_OPERATOR_REAL outwardNy = s.Sfy[faceI]/area;
            const GPU_OPERATOR_REAL outwardNz = s.Sfz[faceI]/area;
            GPU_OPERATOR_REAL releaseUx = poolMeanUx + fluctuationScale*fluctuationUx;
            GPU_OPERATOR_REAL releaseUy = poolMeanUy + fluctuationScale*fluctuationUy;
            GPU_OPERATOR_REAL releaseUz = poolMeanUz + fluctuationScale*fluctuationUz;
            const GPU_OPERATOR_REAL relativeNormal =
                (releaseUx - wall.x)*outwardNx
              + (releaseUy - wall.y)*outwardNy
              + (releaseUz - wall.z)*outwardNz;
            if (relativeNormal > GPU_OPERATOR_R(0.0))
            {
                releaseUx -= GPU_OPERATOR_R(2.0)*relativeNormal*outwardNx;
                releaseUy -= GPU_OPERATOR_R(2.0)*relativeNormal*outwardNy;
                releaseUz -= GPU_OPERATOR_R(2.0)*relativeNormal*outwardNz;
            }
            trial={releaseUx,releaseUy,releaseUz};
            released=true;
        }
        else
        {
            s.pDepositionArea[i]=finiteContact ? storedArea+damage.consumedContactAreaM2
                                              : damage.remainingContactAreaM2;
        }
    }
    const auto result=ugkp::contact::constrain(candidate,wall,trial,released);
    if(!(result.heat>=0) || !std::isfinite(result.heat) || !std::isfinite(result.velocity.norm2())){
        invalidColdContact(s,i,result.heat);
        return;
    }
    recordPoolConstraint(s,i,released,candidate,wall,result);
    s.pTheta[i]=0;
    if(released)
    {
        const GpuReal heat=result.heat+(finiteContact ? support.cancel(s,i,true) : GpuReal(0));
        if(cold1D)ugkp::finishColdWallEnthalpy(s,i,heat);
        else heatConstrainedParticle(s,i,false,heat);
        s.puxOld[i]=s.pux[i]=result.velocity.x;
        s.puyOld[i]=s.puy[i]=result.velocity.y;
        s.puzOld[i]=s.puz[i]=result.velocity.z;
        s.pStuck[i] = 0;
        s.pStuckFaceId[i] = cold1D ? ugkp::spreadBlockedFace(faceI) : -1;

        GPU_RESET_CONTACT_AGE(s, i)
        s.pDepositionArea[i] = 0.0f;
        s.pContactDuration[i] = 0.0f;
        s.pContactMaximumArea[i] = 0.0f;
        s.pContactPeakFraction[i] = 0.0f;
        clearColdWallParticleState(s, i);
    }
    else
    {
        heatConstrainedParticle(s,i,cold1D,result.heat);
        s.pux[i]=s.puy[i]=s.puz[i]=0;
        if(!finiteContact)s.puxOld[i]=s.puyOld[i]=s.puzOld[i]=0;
    }
    s.pStatus[i] = 1;
}

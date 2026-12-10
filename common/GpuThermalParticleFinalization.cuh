#pragma once
#include "wall/ParticleWallFaceInteraction.H"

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
    if (s.particleWallAdhesionDetachment == 0)
    {
        const bool transientContact =
            s.pStuck[i] == Foam::gpuThermal::particleWallTransientRebound
         || s.pStuck[i] == Foam::gpuThermal::particleWallTransientDeposit;
        if (!transientContact)
        {
            GPU_CONTACT_AGE(s, i) = GPU_CONTACT_TIME_ZERO;
            s.puxOld[i] = GPU_OPERATOR_R(0.0);
            s.puyOld[i] = GPU_OPERATOR_R(0.0);
            s.puzOld[i] = GPU_OPERATOR_R(0.0);
        }
#if GPU_CONTACT_SEPARATE_AGE
        s.pTheta[i] = GPU_OPERATOR_R(0.0);
#endif
        s.pux[i] = GPU_OPERATOR_R(0.0);
        s.puy[i] = GPU_OPERATOR_R(0.0);
        s.puz[i] = GPU_OPERATOR_R(0.0);
        s.pStatus[i] = 1;
        return;
    }
    const Foam::gpuThermal::CapillaryDetachmentState capillary =
        Foam::gpuThermal::evaluateCapillaryDetachmentState
        (
            ugkwp::ParticleMaterial{s.rhoSolid},
            s.pT[i],
            s.pd[i],
            s.particleWallAdhesionEnergyScale,
            s.particleWallContactAngleCosine
        );
    const GPU_OPERATOR_REAL wallUx = ugkwp::particleWallVelocityX(s,faceI);
    const GPU_OPERATOR_REAL wallUy = ugkwp::particleWallVelocityY(s,faceI);
    const GPU_OPERATOR_REAL wallUz = ugkwp::particleWallVelocityZ(s,faceI);
                                                                        
                                                                            
    const GPU_OPERATOR_REAL fluctuationUx = candidateUx - poolMeanUx;
    const GPU_OPERATOR_REAL fluctuationUy = candidateUy - poolMeanUy;
    const GPU_OPERATOR_REAL fluctuationUz = candidateUz - poolMeanUz;
    const GPU_OPERATOR_REAL sampledSpecificEnergy =
        GPU_OPERATOR_R(0.5)*sqr3(fluctuationUx, fluctuationUy, fluctuationUz);
    const GPU_OPERATOR_REAL contactAreaScale =
        s.particleWallContactAreaScale[faceI];
    const bool finiteContact =
        s.pStuck[i] == Foam::gpuThermal::particleWallTransientRebound
     || s.pStuck[i] == Foam::gpuThermal::particleWallTransientDeposit;
    const GPU_OPERATOR_TIME contactAge = finiteContact ? GPU_CONTACT_AGE(s, i) : GPU_CONTACT_TIME_ZERO;
    Foam::gpuThermal::CapillaryContactDamageResult damage;
    GPU_OPERATOR_REAL accumulatedDamageArea = GPU_OPERATOR_R(0.0);
    if (finiteContact)
    {
        const GPU_OPERATOR_TIME duration = static_cast<GPU_OPERATOR_TIME>(s.pContactDuration[i]);
        const GPU_OPERATOR_REAL maximumArea = static_cast<GPU_OPERATOR_REAL>(s.pContactMaximumArea[i]);
        const GPU_OPERATOR_REAL peakTimeFraction =
            static_cast<GPU_OPERATOR_REAL>(s.pContactPeakFraction[i]);
        const GPU_OPERATOR_REAL oldDamage = static_cast<GPU_OPERATOR_REAL>(s.pDepositionArea[i]);

        const unsigned char interactionType =
            particleWallFaceInteraction(s,faceI);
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
          : interactionType == Foam::gpuThermal::particleWallColdWall2D
          ? static_cast<GPU_OPERATOR_REAL>(s.pCold2DFrozenArea[i])
          : GPU_OPERATOR_R(0.0);
        const GPU_OPERATOR_REAL remainingArea =
            fmax(kinematicArea, frozenArea) - oldDamage;
        const GPU_OPERATOR_REAL adhesionSpecificEnergyPerArea =
            capillary.adhesionSpecificEnergyJkg
           /capillary.equilibriumContactAreaM2;
        const GPU_OPERATOR_REAL requiredEnergy =
            contactAreaScale*adhesionSpecificEnergyPerArea
           *clampMin(remainingArea, GPU_OPERATOR_R(0.0));

        if (sampledSpecificEnergy >= requiredEnergy)
        {
            const GPU_OPERATOR_REAL residual = sampledSpecificEnergy - requiredEnergy;
            damage = {Foam::gpuThermal::finiteCapillaryValue(residual), true, GPU_OPERATOR_R(0.0), residual};
        }
        else
        {
            const GPU_OPERATOR_REAL consumedArea =
                sampledSpecificEnergy
               /(contactAreaScale*adhesionSpecificEnergyPerArea);
            accumulatedDamageArea = oldDamage + consumedArea;
            damage =
            {
                Foam::gpuThermal::finiteCapillaryValue(accumulatedDamageArea),
                false,
                remainingArea - consumedArea,
                GPU_OPERATOR_R(0.0)
            };
        }
    }
    else
    {
        const GPU_OPERATOR_REAL currentContactAreaM2 =
            static_cast<GPU_OPERATOR_REAL>(s.pDepositionArea[i]);
        damage = Foam::gpuThermal::applyCapillaryContactDamage
        (
            capillary,
            currentContactAreaM2,
            contactAreaScale,
            sampledSpecificEnergy
        );
    }

    GPU_CONTACT_AGE(s, i) = finiteContact ? contactAge : GPU_CONTACT_TIME_ZERO;
#if GPU_CONTACT_SEPARATE_AGE
    s.pTheta[i] = GPU_OPERATOR_R(0.0);
#endif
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
            (releaseUx - wallUx)*outwardNx
          + (releaseUy - wallUy)*outwardNy
          + (releaseUz - wallUz)*outwardNz;
        if (relativeNormal > GPU_OPERATOR_R(0.0))
        {
            releaseUx -= GPU_OPERATOR_R(2.0)*relativeNormal*outwardNx;
            releaseUy -= GPU_OPERATOR_R(2.0)*relativeNormal*outwardNy;
            releaseUz -= GPU_OPERATOR_R(2.0)*relativeNormal*outwardNz;
        }
        const unsigned char model = particleWallFaceInteraction(s,faceI);
        const bool cold1D = model == Foam::gpuThermal::particleWallSolidifyingDeposition;
        GPU_OPERATOR_REAL cancelledPoolHeat = GPU_OPERATOR_REAL(0);
        bool frozenRelease = false;
        GpuReal frozenEnergy = 0;
        if (s.pStuck[i] == Foam::gpuThermal::particleWallTransientRebound)
        {
            const GPU_OPERATOR_REAL frozenArea =
                model == Foam::gpuThermal::particleWallSolidifyingDeposition
                ? static_cast<GPU_OPERATOR_REAL>(s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,i)])
                : model == Foam::gpuThermal::particleWallColdWall2D
                ? static_cast<GPU_OPERATOR_REAL>(s.pCold2DFrozenArea[i]) : GPU_OPERATOR_R(0.0);
            if (frozenArea > GPU_OPERATOR_R(0.0)) {
                frozenRelease = true;





                const GpuReal rx = releaseUx, ry = releaseUy, rz = releaseUz;
                const GpuReal ox = s.puxOld[i], oy = s.puyOld[i], oz = s.puzOld[i];
                cancelledPoolHeat = 0.5*(ox*ox + oy*oy + oz*oz) + frozenReleaseKineticHeat(rx, ry, rz);
                if (!cold1D)
                    frozenEnergy = frozenReleaseNodeEnthalpy(s,i,64) + cancelledPoolHeat;
                releaseUx *= Foam::gpuThermal::frozenContactReleaseFraction;
                releaseUy *= Foam::gpuThermal::frozenContactReleaseFraction;
                releaseUz *= Foam::gpuThermal::frozenContactReleaseFraction;
            }
        }
        if (cold1D)
            ugkp::finishColdWallEnthalpy(s,i,frozenRelease,cancelledPoolHeat);
        s.pux[i] = releaseUx;
        s.puy[i] = releaseUy;
        s.puz[i] = releaseUz;
        s.puxOld[i] = releaseUx;
        s.puyOld[i] = releaseUy;
        s.puzOld[i] = releaseUz;
        s.pStuck[i] = 0;
        s.pStuckFaceId[i] = -1;

        s.pTheta[i] = GPU_OPERATOR_R(0.0);
        GPU_RESET_CONTACT_AGE(s, i)
        s.pDepositionArea[i] = 0.0f;
        s.pContactDuration[i] = 0.0f;
        s.pContactMaximumArea[i] = 0.0f;
        s.pContactPeakFraction[i] = 0.0f;
        clearColdWallParticleState(s, i);
        clearColdWall2DParticleState(s, i);
        if (frozenRelease && !cold1D) publishFrozenReleaseEnergy(s,i,frozenEnergy);
    }
    else
    {
        s.pux[i] = GPU_OPERATOR_R(0.0);
        s.puy[i] = GPU_OPERATOR_R(0.0);
        s.puz[i] = GPU_OPERATOR_R(0.0);
        if (finiteContact)
        {
            s.pDepositionArea[i] =
                accumulatedDamageArea;
        }
        else
        {
            s.puxOld[i] = GPU_OPERATOR_R(0.0);
            s.puyOld[i] = GPU_OPERATOR_R(0.0);
            s.puzOld[i] = GPU_OPERATOR_R(0.0);
            s.pDepositionArea[i] =
                damage.remainingContactAreaM2;
        }
    }
    s.pStatus[i] = 1;
}

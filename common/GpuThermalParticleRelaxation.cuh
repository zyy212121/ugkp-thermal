#pragma once
#if GPU_OPERATOR_THERMAL
#include "wall/ParticleWallFaceInteraction.H"
#include "wall/GpuColdWall1DHandles.cuh"
#include "GpuParticleThermalConsumerDevice.cuh"
#if GPU_CONTACT_SEPARATE_AGE
#include "wall/ParticleSpreadEligibility.H"
#include "wall/ShearDetachment.cuh"
#endif
#endif

template<bool Mobile, class DragModel, bool Cached = false>
__device__ void relaxOneParticleToResidentGas
(
    DeviceState& s,
    const int i,
    const GPU_OPERATOR_TIME dt,
    const DragModel dragModel,
    ParticleFlightVector& sum, double3 from={}
)
{
    if (i >= s.particleCapacity || s.pStatus[i] == 0)
    {
        return;
    }

    const int c = s.pCellId[i];
    if (c < 0 || c >= s.nCells)
    {
        s.pStatus[i] = 0;
#if GPU_OPERATOR_THERMAL
        Foam::gpuWall::releaseColdWall1DHandle(s,i);
#endif
        return;
    }


#if defined(GPU_PAIRED_PARTICLE_HEAT)
    if (Mobile || particleColdProfileNodeCountDevice(s,i) != 8)
        publishPairedParticleGasHeat(s,i,dt);
#endif
    if constexpr (Mobile)
    {
        sum=advanceMobileExchange<DragModel,Cached>(s,i,c,dt,dragModel,from);
        return;
    }
#if GPU_OPERATOR_THERMAL
    if (particleFluxFlight(s)) saveFlightShift(s,i,{});
    if (s.particleDynamics.dispersion) advanceParticleEddyClock(s,i,c);
    const unsigned char wallStateAtStepStart = Mobile
        ? Foam::gpuThermal::particleWallMobile : s.pStuck[i];
    const bool stuck = !Mobile;
    const bool finiteContact =
        wallStateAtStepStart == Foam::gpuThermal::particleWallTransientRebound
     || wallStateAtStepStart == Foam::gpuThermal::particleWallTransientDeposit;
    const int wallFaceAtStepStart = stuck ? s.pStuckFaceId[i] : -1;
    const unsigned char wallInteractionType =
        wallFaceAtStepStart >= 0 && wallFaceAtStepStart < s.nFaces
      ? particleWallFaceInteraction(s,wallFaceAtStepStart)
      : Foam::gpuThermal::particleWallInteractionNone;
    const bool coldWallContact =
        wallInteractionType
     == Foam::gpuThermal::particleWallSolidifyingDeposition;
    const GPU_OPERATOR_REAL ux = stuck ? GPU_OPERATOR_R(0.0) : s.pux[i];
    const GPU_OPERATOR_REAL uy = stuck ? GPU_OPERATOR_R(0.0) : s.puy[i];
    const GPU_OPERATOR_REAL uz = stuck ? GPU_OPERATOR_R(0.0) : s.puz[i];
    if (!finiteContact)
    {
        s.puxOld[i] = ux;
        s.puyOld[i] = uy;
        s.puzOld[i] = uz;
    }

    else if (s.csrCellLocalPathEnabled)
    {
        s.puxOld[i]=s.pux[i];
        s.puyOld[i]=s.puy[i];
        s.puzOld[i]=s.puz[i];
    }
    s.pux[i]=s.puy[i]=s.puz[i]=GpuReal(0);
    if (finiteContact)
    {
#include "operators/FiniteContactRelaxation.inl"
    }
    else if (wallStateAtStepStart == Foam::gpuThermal::particleWallDeposited)
    {
        const int stuckFaceId = s.pStuckFaceId[i];
        if (stuckFaceId < 0 || stuckFaceId >= s.nFaces){asm("trap;");return;}
#if GPU_CONTACT_SEPARATE_AGE
        if (s.particleSurface.stripping)
        {
            // Only the wall-bound directory visits this branch. This particle
            // was attached at stage entry. A just-formed deposit starts next step.
            const int slot=stuckFaceId-s.particleSurface.strippingFirstFace;
            if (slot<0){asm("trap;");return;}
            const auto& step=s.particleSurface.stripping[slot];
            s.pContactAge[i]+=step.exposureSeconds;
            if (s.pContactAge[i]>=s.particleSurface.shearTimeScale)
                releaseShearedDeposit(s,i,stuckFaceId,coldWallContact);
        }
#endif
    }
#endif
}

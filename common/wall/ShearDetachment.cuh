#pragma once
// A released deposit is the original parcel. No wall mass or extra kinetic
// energy is created. Finish the node enthalpy before discarding its profile.
__device__ __noinline__ void releaseShearedDeposit(DeviceState& s,int i,int face,bool coldWall)
{
    if (coldWall) ugkp::finishColdWallEnthalpy(s,i,GpuReal(0));
    s.puxOld[i]=s.pux[i]=ugkwp::particleWallVelocityX(s,face);
    s.puyOld[i]=s.puy[i]=ugkwp::particleWallVelocityY(s,face);
    s.puzOld[i]=s.puz[i]=ugkwp::particleWallVelocityZ(s,face);
    s.pStuck[i]=Foam::gpuThermal::particleWallMobile;
    s.pStuckFaceId[i]=ugkp::spreadBlockedFace(face);
    s.pTheta[i]=0;
    s.pContactAge[i]=0;
    s.pDepositionArea[i]=0;
    s.pContactDuration[i]=0;
    s.pContactMaximumArea[i]=0;
    s.pContactPeakFraction[i]=0;
    clearColdWallParticleState(s,i);
    if (s.particleSurface.recordReleasedMass)
        atomicAdd(&s.particleSurface.stripping[face-s.particleSurface.strippingFirstFace].releasedKg,double(s.pm[i]));
}

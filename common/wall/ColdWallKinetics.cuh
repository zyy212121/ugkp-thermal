#pragma once

__device__ __noinline__ void invalidColdContact(DeviceState& s,int i,double value)
{
    using namespace ugkp::diagnostics;
    recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,33002,33,0,
        EntityKind::Particle,i,-1,value,0,0,Quantity::InternalEnergy));
}

__device__ inline void recordColdWallWork(DeviceState& s,int i,double specificWork)
{
    if (specificWork != 0) atomicAdd(s.rejectedImpactTotals+7,double(s.pm[i])*specificWork);
}

struct ContactWallVelocity
{
    GpuReal x,y,z;
    __device__ ContactWallVelocity(const DeviceState& s,int f)
    : x(ugkwp::particleWallVelocityX(s,f)), y(ugkwp::particleWallVelocityY(s,f)),
      z(ugkwp::particleWallVelocityZ(s,f)) {}

    __device__ GpuReal cancel(DeviceState& s,int i,bool entrained) const
    {
        const GpuReal u=s.puxOld[i]-x, v=s.puyOld[i]-y, w=s.puzOld[i]-z;
        recordColdWallWork(s,i,-(u*x+v*y+w*z));
        const GpuReal carry=x*x+y*y+z*z;
        if (entrained && carry>0) atomicAdd(s.rejectedImpactTotals+8,0.5*double(s.pm[i])*carry);
        return GpuReal(.5)*(u*u+v*v+w*w);
    }
};

__device__ inline GpuReal dissipateColdRebound
(
    DeviceState& s,int i,int face,bool atRest,GpuReal energy,GpuReal fraction
)
{
    const ContactWallVelocity wall(s,face);
    if (atRest)
    {
        const auto heat=wall.cancel(s,i,false);
        s.puxOld[i]=wall.x;
        s.puyOld[i]=wall.y;
        s.puzOld[i]=wall.z;
        return heat;
    }
    if (!(energy>0 && fraction>0)) return 0;
    const GpuReal factor=Foam::gpuThermal::coldWallSolidifiedReboundFactor(energy,fraction);
    const GpuReal inv=GpuReal(1)/s.magSf[face];
    const GpuReal nx=s.Sfx[face]*inv, ny=s.Sfy[face]*inv, nz=s.Sfz[face]*inv;
    const GpuReal un=(s.puxOld[i]-wall.x)*nx+(s.puyOld[i]-wall.y)*ny+(s.puzOld[i]-wall.z)*nz;
    const GpuReal impulse=(GpuReal(1)-factor)*un;
    s.puxOld[i]-=impulse*nx;
    s.puyOld[i]-=impulse*ny;
    s.puzOld[i]-=impulse*nz;
    recordColdWallWork(s,i,-impulse*(wall.x*nx+wall.y*ny+wall.z*nz));
    return GpuReal(.5)*impulse*(un+factor*un);
}

#pragma once
#include "gasTransport/GasPoreWork.H"

__global__ void applyGasVolumeFractionSourceKernel(DeviceState* sp, const GPU_OPERATOR_TIME)
{
    DeviceState& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (!ugkp::diagnostics::blockMayProceed(s.diagnostics) || c>=s.nCells) return;
    using R=GPU_OPERATOR_REAL;
    using namespace ugkp::diagnostics;
    const R oldVoid=s.epsGPrev[c], newVoid=R(1)-s.momRhoP[c]/s.rhoSolid;
    if (!(oldVoid>R(0) && oldVoid<=R(1) && newVoid>R(0) && newVoid<=R(1)))
    {
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,39610,30,0,
            EntityKind::Cell,c,-1,newVoid,oldVoid));
        return;
    }
    if (oldVoid==newVoid) return;
    R rho,mx,my,mz;
    ugkwp::GasEnergyScalar<DeviceState> energy;
    if (!ugkwp::gasPoreUpdate(s,c,oldVoid,newVoid,rho,mx,my,mz,energy))
    {
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,39611,30,0,
            EntityKind::Cell,c,-1,s.rhoE[c],s.rho[c]));
        return;
    }
    const R gain=oldVoid/newVoid;
    if (s.sstConfigured)
    {
        s.rhoK[c]*=gain;
        s.rhoOmega[c]*=gain;
    }
#ifdef GPU_GAS_POROSITY_SPECIES
    GPU_GAS_POROSITY_SPECIES(s,c,gain);
#endif
    s.rho[c]=rho; s.rhoUx[c]=mx; s.rhoUy[c]=my; s.rhoUz[c]=mz;
    s.rhoE[c]=energy;
    s.epsGPrev[c]=newVoid;
}

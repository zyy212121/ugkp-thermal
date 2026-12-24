#pragma once
#include "SteadyChemistryResidual.cuh"
#include <cmath>
#include <limits>

__global__ void steadyGasSpatialResidualKernel(DeviceState* sp)
{
    DeviceState& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=s.nCells)return;
    constexpr int Ns=ugkwp::compiledGasSpecies;
    GpuReal r[7+Ns]={};
    GpuReal volumeFlux=0;
    bool constrainedOmega=ugkwp::gasBoundaryLayerOwnerSlot(s,c)>=0;
    for(int j=0;j<s.cellPlaneCount[c];++j)
    {
        const int f=s.cellFaceId[s.cellPlaneStart[c]+j];
        const GpuReal sign=s.faceOwner[f]==c?-1:1;
        r[0]+=sign*s.gasPhiRho[f];
        r[1]+=sign*s.gasPhiRhoUx[f];
        r[2]+=sign*s.gasPhiRhoUy[f];
        r[3]+=sign*s.gasPhiRhoUz[f];
        r[4]+=sign*s.gasPhiRhoE[f];
        if(ugkwp::mixtureGasActive(s))
            for(int k=0;k<Ns;++k)r[5+k]+=sign*s.gasSpecies.flux[k*s.nFaces+f];
        if(s.sstConfigured)
        {
            r[5+Ns]+=sign*s.sstPhiRhoK[f];
            r[6+Ns]+=sign*s.sstPhiRhoOmega[f];
            volumeFlux-=sign*s.gasPhiRho[f]/sstFaceDensity(s,f);
            constrainedOmega=constrainedOmega||
                ((s.sstWallTreatment==0||s.sstWallTreatment==1||s.sstWallTreatment==2)
                 &&f>=s.nInternalFaces&&s.riemannBoundaryKind[f]==2);
        }
    }
    for(int k=0;k<7+Ns;++k)r[k]/=s.V[c];
    if(!steadyAddChemistryResidual(s,c,r+5))
    {

        for(int k=0;k<7+Ns;++k)s.gasSteadyResidual[k*s.nCells+c]=NAN;
        return;
    }
    r[1]+=s.rho[c]*s.gravityX;
    r[2]+=s.rho[c]*s.gravityY;
    r[3]+=s.rho[c]*s.gravityZ;
    r[4]+=s.rhoUx[c]*s.gravityX+s.rhoUy[c]*s.gravityY+s.rhoUz[c]*s.gravityZ;
    if(s.sstConfigured)
    {
        GpuReal sourceK=0,sourceOmega=0;
        if(!sstSourcesForCell(s,c,GpuReal(volumeFlux/s.V[c]),sourceK,sourceOmega))return;
        r[5+Ns]+=sourceK;
        r[6+Ns]=constrainedOmega?0:r[6+Ns]+sourceOmega;
    }
    for(int k=0;k<7+Ns;++k)s.gasSteadyResidual[k*s.nCells+c]=std::fabs(r[k]);
}

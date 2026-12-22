#pragma once
#include "../wall/ParticleWallPlaneIndices.cuh"

__host__ __device__ __forceinline__ bool particleFluxFlight(const DeviceState& s)
{
    return s.particleDynamics.flightPlanes!=nullptr && !ugkwp::gasMovingGeometry(s);
}

// The exchange coefficients are dead after the mobile update. Reuse three
// planes for twice the position-only drift; never add it to physical momentum.
struct ParticleFlightVector { GpuReal x,y,z; };

__device__ __forceinline__ ParticleFlightVector particleFlightShift(const DeviceState& s,int i)
{
    if (!particleFluxFlight(s)) return {};
    const auto* a=s.particleDynamics.exchangeScratch+i;
    const auto n=std::size_t(s.particleCapacity);
    return {a[0],a[n],a[2*n]};
}

__device__ __forceinline__ void saveFlightShift(const DeviceState& s,int i,ParticleFlightVector v)
{
    auto* a=s.particleDynamics.exchangeScratch+i;
    const auto n=std::size_t(s.particleCapacity);
    a[0]=v.x; a[n]=v.y; a[2*n]=v.z;
}

__device__ __forceinline__ GpuReal flightVelocitySum(GpuReal before,GpuReal after,GpuReal shift)
{
    return (before+after)+shift;
}

__device__ __forceinline__ ParticleFlightVector particleFlightSum(const DeviceState& s,int i)
{
    const auto shift=particleFlightShift(s,i);
    return {
        flightVelocitySum(s.puxOld[i],s.pux[i],shift.x),
        flightVelocitySum(s.puyOld[i],s.puy[i],shift.y),
        flightVelocitySum(s.puzOld[i],s.puz[i],shift.z)};
}

// Both cells use the same oriented face flux. Bound its carrier normal
// by the two cell velocities before applying the donor's signed height.
__device__ inline void snapshotFlightPlanes(DeviceState& s,int c,int lane,int lanes)
{
#if GPU_OPERATOR_THERMAL
    const auto& flow=s.particleDynamics.flow;
    const auto* movingNormal=flow.movingMesh && *flow.movingMesh ? flow.movingCarrierNormal : nullptr;
#endif
    const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    for (int k=begin+lane;k<end;k+=lanes)
    {
        const int f=s.cellFaceId[k];
        auto& out=s.particleDynamics.flightPlanes[k];
        if (f<0 || f>=s.nFaces || !(s.magSf[f]>0)) {out={};continue;}
        const GpuReal area=s.magSf[f];
        const GpuReal nx=s.Sfx[f]/area,ny=s.Sfy[f]/area,nz=s.Sfz[f]/area;
        const GpuReal h=GpuReal((s.faceCx[f]-s.Cx[c])*nx
            +(s.faceCy[f]-s.Cy[c])*ny+(s.faceCz[f]-s.Cz[c])*nz);
        const int owner=s.faceOwner[f];
        if (!((owner==c ? h : -h)>GpuReal(0))) {out={};continue;}
        GpuReal residual=0;
        const int peer=coupledFaceNeighbour(s,f);
        if (peer>=0 && peer<s.nCells)
        {
            const int other=owner==c ? peer : owner;
            const GpuReal u=nx*s.Ux[c]+ny*s.Uy[c]+nz*s.Uz[c];
            const GpuReal v=nx*s.Ux[other]+ny*s.Uy[other]+nz*s.Uz[other];
            const GpuReal normal=
#if GPU_OPERATOR_THERMAL
                movingNormal ? movingNormal[f] :
#endif
                s.gasPhiRho[f]/(area*sstFaceDensity(s,f));
            const GpuReal bounded=clampRange(normal,fmin(u,v),fmax(u,v));
            residual=finiteOr((bounded-u)*h,GpuReal(0));
        }
        // Normalization and carrier crossing rates are common to all
        // parcels in the cell. Keep the velocity of each parcel separate.
        const GpuReal x=nx/h,y=ny/h,z=nz/h;
        const GpuReal n2=x*x+y*y+z*z;
        if (!(n2>=std::numeric_limits<GpuReal>::min() && n2<=std::numeric_limits<GpuReal>::max()))
        {
            out={};
            continue;
        }
        const GpuReal rate=x*s.Ux[c]+y*s.Uy[c]+z*s.Uz[c];
        out={x,y,z,residual,GpuReal(1)/n2,fmax(fabs(rate),fabs(rate+residual*n2))};
    }
}

template<bool GasWall>
__global__ void snapshotParticleGasCouplingStateKernel(DeviceState* sp,int planeLog)
{
    DeviceState& s=*sp;
    const unsigned index=blockIdx.x*blockDim.x+threadIdx.x;
    // Independent plane and cell snapshots share the same launch.
    if (planeLog>=0)
    {
        const int parent=index>>planeLog;
        const int lanes=1<<planeLog;
        if (parent<s.nCells) snapshotFlightPlanes(s,parent,index&(lanes-1),lanes);
    }
    if (index>=unsigned(s.nCells)) return;
    const int c=int(index);
    if (GasWall && s.particleDynamics.lift)
    {
        const auto& flow=s.particleDynamics.flow;
        const GpuReal x = finiteOr(flow.gradUzY[c],GPU_R(0.0)) - finiteOr(flow.gradUyZ[c],GPU_R(0.0));
        const GpuReal y = finiteOr(flow.gradUxZ[c],GPU_R(0.0)) - finiteOr(flow.gradUzX[c],GPU_R(0.0));
        const GpuReal z = finiteOr(flow.gradUyX[c],GPU_R(0.0)) - finiteOr(flow.gradUxY[c],GPU_R(0.0));
        s.particleDynamics.spin[c] = {x,y,z,sqrt(x*x+y*y+z*z)};
    }
#if GPU_OPERATOR_THERMAL
    const bool lens = s.particleWallHeatTransferEnabled != 0;
#else
    constexpr bool lens = false;
#endif
    if (GasWall || lens)
        s.particleDynamics.wallPlanes[c] = particleWallPlaneIndices(s, c, GasWall, lens);
    const GpuReal temperature = clampMin(finiteOr(s.Tgas[c], s.TgasMin), s.TgasMin);
    s.couplingPrimitive[c] = {
        temperature,
        finiteOr(s.Ux[c], GPU_OPERATOR_R(0.0)),
        finiteOr(s.Uy[c], GPU_OPERATOR_R(0.0)),
        finiteOr(s.Uz[c], GPU_OPERATOR_R(0.0))
    };
    const bool heat = s.solveParticleTemperature && s.particleGasHeatTransferModelId;
    const bool needConductivity = heat || lens;
    s.couplingTransport[c] = {
        clampMin(finiteOr(s.rho[c], s.rhoMin), s.rhoMin),
        ugkwp::gasCellMolecularViscosityAt(s,c,temperature),
        needConductivity ? molecularGasConductivity(s,c,temperature) : GpuReal(0),
        heat ? ugkwp::gasCellPrandtlOneThird(s,c) : GpuReal(0)
    };
}

__device__ unsigned long long mixSeed(unsigned long long x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

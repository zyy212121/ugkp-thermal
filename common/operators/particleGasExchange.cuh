#pragma once
#include "GpuParticleCellReduction.cuh"
#include "ParticleExchangeHeat.H"
#include "swapParticlePointerDevice.cuh"
#include "particleExternalAcceleration.cuh"
#include "ParticleResidentInterval.H"
#include "particleGasReservoir.cuh"
#include "wall/ParticleNearWallGas.cuh"

__host__ __device__ inline bool gasDragModelActive(const int modelId)
{
    return modelId!=ugkp::exchange::none;
}

__device__ __forceinline__ bool exchangeParticleMobile(const DeviceState& s,int i)
{
#if GPU_OPERATOR_THERMAL
    return s.pStuck[i]==Foam::gpuThermal::particleWallMobile;
#else
    return true;
#endif
}

__device__ __forceinline__ bool exchangeParticleHeatActive(const DeviceState& s,int i)
{
    if (!s.solveParticleTemperature || !s.particleGasHeatTransferModelId) return false;
#if GPU_OPERATOR_THERMAL
    return !s.particleStuckModelConfigured || !s.particleContactHeatEpoch[i];
#else
    return true;
#endif
}

struct ExchangeResponse
{
    GpuReal drag, lambda, dx, dy, dz, ex, ey, ez, decay, heat, temperature, seenT;
};

template<class DragModel, class Seen>
__device__ __forceinline__ ExchangeResponse particleExchangeResponse
(
    const DeviceState& s, int i, int c, GpuTime dt, const DragModel& model, bool mobile
)
{
    ExchangeResponse p{};
    const auto cell=particleCouplingGas(s,c);
    ParticleSeenGas gas=cell;
    GpuReal response=1;
    ParticleGasWallHit hit{-1,-1,0};
    if constexpr (Seen::wallScan)
    {
        if (Seen::velocity || mobile)
        {
            hit=Seen::wall(s,i,c);
            gas=Seen::sample(s,i,c,cell,hit);
            if constexpr (Seen::sublayerDrag)
                response=particleNearWallMomentumFraction(s,hit);
        }
    }
    const GpuReal rho=s.couplingTransport[c].density;
    const GpuReal mu=clampMin(s.couplingTransport[c].viscosity,GPU_R(1e-30));
    const GpuReal d=clampMin(finiteOr(s.pd[i],s.particleDiameterFallback),GPU_R(1e-12));
    const GpuReal x=gas.ux-(mobile?s.pux[i]:GpuReal(0));
    const GpuReal y=gas.uy-(mobile?s.puy[i]:GpuReal(0));
    const GpuReal z=gas.uz-(mobile?s.puz[i]:GpuReal(0));
    const GpuReal speed=std::sqrt(sqr3(x,y,z));
    const GpuReal t=GpuReal(dt);
    const auto acceleration=mobile?particleExternalAcceleration(s,c):ParticleExternalAcceleration{};
    p.ex=t*acceleration.x; p.ey=t*acceleration.y; p.ez=t*acceleration.z;
    if (gasDragModelActive(s.dragModelId))
    {
        const GpuReal rate=clampMin(dragInverseTimeDevice(s,c,rho,s.epsGPrev[c],d,speed,model),GpuReal(0));
        const GpuReal a=-std::expm1(-rate*t);
        const GpuReal j=rate>0?a/rate:t;
        p.drag=a; p.lambda=a*response;
        p.dx=a*x; p.dy=a*y; p.dz=a*z;
        p.decay=a*(GpuReal(2)-a);
        if (mobile)
        {
            p.dx+=(j-t)*acceleration.x;
            p.dy+=(j-t)*acceleration.y;
            p.dz+=(j-t)*acceleration.z;
            if constexpr (Seen::lift)
            {
                const auto lift=ParticleSaffmanMeiLift::acceleration(s,c,gas,hit,
                    s.pux[i],s.puy[i],s.puz[i],d,rho,mu);
                p.dx+=j*lift.x; p.dy+=j*lift.y; p.dz+=j*lift.z;
            }
        }
    }
    if (mobile && exchangeParticleHeatActive(s,i))
    {
        const GpuReal re=rho*d*speed/mu;
        const GpuReal nu=ugkwp::ranzMarshallNuFromPrOneThird(re,s.couplingTransport[c].prandtlOneThird);
        p.seenT=clampMin(gas.T,s.TgasMin);
        const GpuReal k=p.seenT==cell.T ? s.couplingTransport[c].conductivity
            : molecularGasConductivity(s,c,p.seenT);
        p.temperature=clampRange(s.pT[i],s.TpMin,s.TpMax);
        p.heat=ugkwp::particleExchangeHeatCoefficient(p.temperature,p.seenT,
            GpuReal(s.TpMin),GpuReal(s.TpMax),GpuReal(6)*nu*k*GpuReal(dt)/(s.rhoSolid*d*d),
            ugkwp::ParticleMaterial{s.rhoSolid}.caloric);
    }
    return p;
}

struct MobileExchangeView
{
    enum Field { lambda, drag, heat, seenT, fields };
    static_assert(int(fields)==ParticleGasDynamicsState::exchangeFields);
    GpuReal* dx;
    GpuReal* dy;
    GpuReal* dz;
    GpuReal* slot;
    std::size_t stride;

    __device__ void store(const ExchangeResponse& p, const DeviceState& s, int c) const
    {
        slot[lambda*stride]=p.lambda;
        *dx=p.dx;
        *dy=p.dy;
        *dz=p.dz;
        slot[heat*stride]=p.heat;
        if (s.particleDynamics.wallPlanes[c].x!=noParticleWallPlane)
        {
            slot[drag*stride]=p.drag;
            slot[seenT*stride]=p.seenT;
        }
    }

    __device__ void load(ExchangeResponse& p, const DeviceState& s, int c) const
    {
        p.lambda=__ldcs(slot+lambda*stride);
        p.dx=__ldcs(dx);
        p.dy=__ldcs(dy);
        p.dz=__ldcs(dz);
        p.heat=__ldcs(slot+heat*stride);
        if (s.particleDynamics.wallPlanes[c].x!=noParticleWallPlane)
        {
            p.drag=__ldcs(slot+drag*stride);
            p.seenT=__ldcs(slot+seenT*stride);
        }
        else
        {
            p.drag=p.lambda;
            p.seenT=particleCouplingGas(s,c).T;
        }
        p.decay=p.drag*(GpuReal(2)-p.drag);
    }
};

__device__ __forceinline__ MobileExchangeView mobileExchangeView(const DeviceState& s,int i)
{
    return {s.puxOld+i,s.puyOld+i,s.puzOld+i,s.particleDynamics.exchangeScratch+i,std::size_t(s.particleCapacity)};
}

template<class Combine>
__device__ __forceinline__ bool combineExchangeByCell(int c, Combine combine)
{
    if constexpr (sizeof(GpuReal)!=sizeof(float)) return true;
    return combineParticleCell<32>(c,combine);
}

template<class DragModel,class Seen>
__global__ void accumulateParticleGasExchangeKernel(DeviceState* sp,GpuTime requested,DragModel model)
{
    DeviceState& s=*sp;
    const auto dt=ugkwp::particleResidentStepDt(s,requested);
    const int count=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x)
    {
        if (!s.pStatus[i]) continue;
        const bool mobile=exchangeParticleMobile(s,i);
        if (!mobile && (!gasDragModelActive(s.dragModelId) || s.pStatus[i]!=1)) continue;
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        const auto p=particleExchangeResponse<DragModel,Seen>(s,i,c,dt,model,mobile);
        if constexpr (Seen::wallScan)
        {
            if (mobile)
            {
                mobileExchangeView(s,i).store(p,s,c);
                if constexpr (Seen::dispersion) advanceParticleEddyClock(s,i,c);
            }
        }
        const GpuReal m=ugkp::particleMass(s,i);
        auto* a=s.particleExchange+ugkp::exchange::stride*c;
        GpuReal sums[9]={};
        GpuReal thermalReach=0;
        constexpr bool grouped=sizeof(GpuReal)==sizeof(float);
        const auto add=[&](int field,GpuReal value)
        {
            if constexpr (grouped) sums[field]=value;
            else atomicAdd(a+field,value);
        };
        const bool drag=gasDragModelActive(s.dragModelId);
        if (drag)
        {
            add(0,m*p.lambda);
            add(1,-m*p.dx); add(2,-m*p.dy); add(3,-m*p.dz);
            if (mobile && p.decay>0)
            {
                const GpuReal cx=p.dx+p.drag*(s.pux[i]-s.couplingPrimitive[c].ux+GPU_R(0.5)*p.ex);
                const GpuReal cy=p.dy+p.drag*(s.puy[i]-s.couplingPrimitive[c].uy+GPU_R(0.5)*p.ey);
                const GpuReal cz=p.dz+p.drag*(s.puz[i]-s.couplingPrimitive[c].uz+GPU_R(0.5)*p.ez);
                const GpuReal l=p.drag-p.lambda;
                const GpuReal work=(m/p.decay)*sqr3(cx,cy,cz);
                if (work>0) add(7,work);
                if (l!=0) add(8,(m/p.decay)*l*l);
            }
        }
        if (p.heat>0)
        {
            const GpuReal h=m*p.heat, q=h*(p.temperature-p.seenT);
            add(4,h); add(5,q);
            if (q<0) add(6,-q);
            thermalReach=p.heat>ugkwp::ParticleMaterial{s.rhoSolid}.caloric.solidCp
                ? s.TpMax-s.TpMin : max(s.TpMax-p.seenT,p.seenT-s.TpMin);
            if constexpr (!grouped)
                atomicMax(reinterpret_cast<unsigned long long*>(a+9),
                    static_cast<unsigned long long>(__double_as_longlong(double(thermalReach))));
        }
        else if (!drag) continue;
        if constexpr (grouped)
        {
            const bool leader=combineExchangeByCell(c,[&](unsigned mask,int other)
            {
                #pragma unroll
                for (int field=0;field<9;++field)
                    sums[field]+=__shfl_sync(mask,sums[field],other);
                thermalReach=max(thermalReach,__shfl_sync(mask,thermalReach,other));
            });
            if (!leader) continue;
            if (drag)
            {
                atomicAdd(a,sums[0]);
                atomicAdd(a+1,sums[1]); atomicAdd(a+2,sums[2]); atomicAdd(a+3,sums[3]);
                if (sums[7]>0) atomicAdd(a+7,sums[7]);
                if (sums[8]>0) atomicAdd(a+8,sums[8]);
            }
            if (sums[4]>0)
            {
                atomicAdd(a+4,sums[4]); atomicAdd(a+5,sums[5]);
                if (sums[6]>0) atomicAdd(a+6,sums[6]);
                atomicMax(reinterpret_cast<unsigned*>(a+9),__float_as_uint(float(thermalReach)));
            }
        }
    }
}

__global__ void applyParticleGasExchangeKernel(DeviceState* sp)
{
    DeviceState& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    auto* a=s.particleExchange+ugkp::exchange::stride*c;
    const GpuReal reserved=s.particleExchangeEnergy[c];
    s.particleExchangeEnergy[c]=0;
    if (a[0]==0 && a[4]==0 && a[1]==0 && a[2]==0 && a[3]==0 && a[7]==0)
    {
        a[4]=1;
        return;
    }
    const GpuReal volume=pairedGasPhysicalVolume(s,c);
    const GpuReal rho=s.couplingTransport[c].density, mg=volume*rho;
    const GpuReal inv=GpuReal(1)/(mg+a[0]);
    GpuReal x=a[1]*inv, y=a[2]*inv, z=a[3]*inv;
    // Apply the optional reflection to the ensemble response, once after
    // reduction, before both work reservation and the paired corrections.
    if(s.gasBoundaryProgram.noSwirl)
        s.gasBoundaryProgram.wedges[0].mirrorMean(x,y,z);
    const GpuReal cg=ugkwp::particleGasHeatCapacity(s,c,volume,
        mg*s.Rgas/clampMin(s.gammaGas-GpuReal(1),OfSmall));
    const GpuReal dT=a[4]>0 ? a[5]/(cg+a[4]) : GpuReal(0);
    const GpuReal heatingRoom=clampMin(s.TpMax-s.couplingPrimitive[c].temperature,GpuReal(0));
    const GpuReal permittedDT=dT>heatingRoom ? heatingRoom : dT;
    if (permittedDT<dT)
    {
        if (auto* totals=s.particleDynamics.heatLimitTotals)
        {
            atomicAdd(&totals->cellSteps,1ULL);
            atomicAdd(&totals->deferredRequest,double(cg)*double(dT-permittedDT));
        }
    }
    const bool splitHeat=a[4]>0 && (permittedDT<dT || a[9]+std::abs(dT)>=s.TpMax-s.TpMin);
    const GpuReal releaseFraction=splitHeat && a[5]>0
        ? clampRange((a[6]+cg*permittedDT)/(a[6]+a[5]),GpuReal(0),GpuReal(1)) : GpuReal(1);
    const GpuReal uptakeFraction=splitHeat && a[5]<0 && a[6]>0
        ? clampRange((clampMin(a[6]+a[5],GpuReal(0))-cg*permittedDT)/a[6],GpuReal(0),GpuReal(1)) : GpuReal(1);
    const GpuReal heat=splitHeat ? a[6]*uptakeFraction : (dT<0 && a[9]>0
        ? a[6]*clampMin(GpuReal(1)+dT/a[9],GpuReal(0))
        : a[6]+a[4]*clampMin(dT,GpuReal(0)));
    const GpuReal work=a[7]+(a[8]-GPU_R(0.5)*mg)*sqr3(x,y,z);
    const GpuReal cost=heat+clampMin(work,GpuReal(0));
    const GpuReal roundoff=GpuReal(32)*std::numeric_limits<GpuReal>::epsilon()*s.rhoE[c];
    const GpuReal available=(s.rhoE[c]-pairedGasEnergyFloor(s,c)-roundoff)*volume-reserved;
    const GpuReal scale=cost>0 ? clampRange(available/cost,GpuReal(0),GpuReal(1)):GpuReal(1);
    a[0]=x; a[1]=y; a[2]=z; a[3]=splitHeat ? GpuReal(0) : dT; a[4]=scale;
    a[5]=releaseFraction; a[6]=uptakeFraction;
    s.rhoUx[c]+=rho*(scale*x);
    s.rhoUy[c]+=rho*(scale*y);
    s.rhoUz[c]+=rho*(scale*z);
}

// In the dilute tracer limit the carrier normal tends to the shared
// value at an isolated internal face. Keep this displacement separate
// from the physical velocity and two-way energy exchange.
__device__ __forceinline__ ParticleFlightVector mobileFlightShift
(
    const DeviceState& s,int i,int c,const ExchangeResponse& p,GpuReal scale,
    GpuReal vx,GpuReal vy,GpuReal vz, double3 from
)
{
    if (!(p.lambda>0 && p.drag>0 && scale>0)) return {};
    const GpuReal d=clampMin(finiteOr(s.pd[i],s.particleDiameterFallback),GPU_R(1e-12));
    const GpuReal tau=s.rhoSolid*d*d/(GpuReal(18)*fmax(s.couplingTransport[c].viscosity,GPU_R(1e-30)));
    const GpuReal x=GpuReal(from.x-s.Cx[c]),y=GpuReal(from.y-s.Cy[c]),z=GpuReal(from.z-s.Cz[c]);
    // Start with uncoupled linear normal profiles v. One Richardson step
    // for (I+sum w nn^T)u=sum w du n with step 1/(1+sum w) keeps
    // orthogonal components independent and constrains skew-face leakage.
    GpuReal dx=0,dy=0,dz=0,total=1;
    GpuReal ax=0,ay=0,az=0,xx=0,xy=0,xz=0,yy=0,yz=0,zz=0;
    const int start=s.cellPlaneStart[c],end=start+s.cellPlaneCount[c];
    #pragma unroll 2
    for (int k=start;k<end;++k)
    {
        const auto q=s.particleDynamics.flightPlanes[k];
        const GpuReal r=fmin(GpuReal(1),fmax(GpuReal(0),q.x*x+q.y*y+q.z*z));
        const GpuReal inv=GpuReal(1)/fmax(GpuReal(1)-r,std::numeric_limits<GpuReal>::epsilon());
        const GpuReal w=r*inv, normalWeight=w*q.invNorm2;
        const GpuReal pc=q.x*vx+q.y*vy+q.z*vz;
        const GpuReal st=tau*fmax(fabs(pc),q.carrierRate);
        const GpuReal a=r*q.residual*(GpuReal(1)/(GpuReal(1)+st*st));
        const GpuReal b=a*inv;
        total+=w;
        ax+=a*q.x; ay+=a*q.y; az+=a*q.z;
        dx+=b*q.x; dy+=b*q.y; dz+=b*q.z;
        const GpuReal tx=normalWeight*q.x,ty=normalWeight*q.y,tz=normalWeight*q.z;
        xx+=tx*q.x; xy+=tx*q.y; xz+=tx*q.z;
        yy+=ty*q.y; yz+=ty*q.z; zz+=tz*q.z;
    }
    dx+=(yy+zz)*ax-xy*ay-xz*az;
    dy+=(xx+zz)*ay-xy*ax-yz*az;
    dz+=(xx+yy)*az-xz*ax-yz*ay;
    const GpuReal response=fmin(GpuReal(1),p.lambda/p.drag);
    const GpuReal factor=GpuReal(2)*scale*response/total;
    return {dx*factor,dy*factor,dz*factor};
}

template<class DragModel,bool Cached>
__device__ __forceinline__ ParticleFlightVector advanceMobileExchange
(DeviceState& s,int i,int c,GpuTime dt,const DragModel& model,double3 from)
{
    ExchangeResponse p{};
    if constexpr (Cached)
    {
        mobileExchangeView(s,i).load(p,s,c);
        const auto acceleration=particleExternalAcceleration(s,c);
        p.ex=GpuReal(dt)*acceleration.x;
        p.ey=GpuReal(dt)*acceleration.y;
        p.ez=GpuReal(dt)*acceleration.z;
        if (p.heat>0) p.temperature=clampRange(s.pT[i],s.TpMin,s.TpMax);
    }
    else
        p=particleExchangeResponse<DragModel,ParticleCellMeanGas>(s,i,c,dt,model,true);
    const auto* a=s.particleExchange+ugkp::exchange::stride*c;
    const GpuReal scale=a[4];
    const GpuReal ux=s.pux[i],uy=s.puy[i],uz=s.puz[i];
    const GpuReal dx=scale*(p.dx+p.lambda*a[0]);
    const GpuReal dy=scale*(p.dy+p.lambda*a[1]);
    const GpuReal dz=scale*(p.dz+p.lambda*a[2]);
    const GpuReal vx=(ux+p.ex)+dx, vy=(uy+p.ey)+dy, vz=(uz+p.ez)+dz;
    if (s.csrCellLocalPathEnabled)
    {
        s.puxOld[i]=vx; s.puyOld[i]=vy; s.puzOld[i]=vz;
    }
    else
    {
        s.puxOld[i]=ux; s.puyOld[i]=uy; s.puzOld[i]=uz;
        s.pux[i]=vx; s.puy[i]=vy; s.puz[i]=vz;
    }
    const GpuReal theta=s.pTheta[i];
    s.pTheta[i]=theta*clampMin(GpuReal(1)-scale*p.decay,GpuReal(0));
    GpuReal energy=GPU_R(0.5)*((vx+ux)*(vx-(ux+p.ex))
        +(vy+uy)*(vy-(uy+p.ey))+(vz+uz)*(vz-(uz+p.ez)))
        +GPU_R(1.5)*(s.pTheta[i]-theta);
    if (p.heat>0)
    {
        const auto law=ugkwp::ParticleMaterial{s.rhoSolid}.caloric;
        const GpuReal q=p.heat*((p.seenT+a[3])-p.temperature)
            *(p.seenT>p.temperature ? a[6] : a[5]);
        const GpuReal prior=readParticleHeatRemainder(s,i);
        ugkwp::ParticleThermalCarry<GpuReal> state{p.temperature,prior};
        const auto result=ugkwp::publishParticleThermalHeat(state,scale*q,s.TpMin,s.TpMax,law);
        if (result.valid)
        {
            GpuReal accepted=result.acceptedSpecificHeat;
            if (scale<1 && q>0 && accepted>scale*q)
            {
                if constexpr(sizeof(GpuReal)==sizeof(float)){
                    const GpuReal released=law.enthalpy(state.temperature)-law.enthalpy(p.temperature);
                    const GpuReal budget=scale*q;
                    const GpuReal next=std::nextafter((budget-released)+prior,-std::numeric_limits<GpuReal>::infinity());
                    accepted=released+(next-prior);
                    state.specificEnthalpyResidual=next;
                }else{
                    const GpuReal lowered=std::nextafter(state.temperature,p.temperature);
                    accepted=law.enthalpy(lowered)-law.enthalpy(p.temperature);
                    state.temperature=lowered;
                }
                if (accepted>scale*q || accepted<0) {state={p.temperature,prior};accepted=0;}
            }
            s.pT[i]=state.temperature;
            storeParticleHeatRemainder(s,i,state.specificEnthalpyResidual);
            energy+=accepted;
        }
    }
    if (energy!=0)
    {
        GpuEnergy transferred=GpuEnergy(ugkp::particleMass(s,i))*energy;
        const bool leader=combineExchangeByCell(c,[&](unsigned mask,int other)
        {
            transferred+=__shfl_sync(mask,transferred,other);
        });
        if (leader) atomicAdd(s.particleExchangeEnergy+c,transferred);
    }
    ParticleFlightVector shift{};
    if (particleFluxFlight(s))
    {
        shift=mobileFlightShift(s,i,c,p,scale,
            GpuReal(0.5)*(ux+vx),GpuReal(0.5)*(uy+vy),GpuReal(0.5)*(uz+vz),from);
        saveFlightShift(s,i,shift);
    }
    return {
        flightVelocitySum(ux,vx,shift.x),
        flightVelocitySum(uy,vy,shift.y),
        flightVelocitySum(uz,vz,shift.z)};
}

__global__ void settleParticleGasExchangeEnergyKernel(DeviceState* sp)
{
    DeviceState& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    if (!c && s.csrCellLocalPathEnabled) swapParticleVelocityLevels(s);
    const GpuEnergy q=s.particleExchangeEnergy[c];
    s.rhoE[c]-=q/pairedGasPhysicalVolume(s,c);
    recoverGasPrimitiveCell(s,c);
}

#pragma once
#include "ParticleExchangeHeat.H"
#include "particleExternalAcceleration.cuh"
#include "ParticleResidentInterval.H"
#include "particleGasReservoir.cuh"
#include "wall/ParticleSeenGas.cuh"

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
#if GPU_OPERATOR_THERMAL
    ParticleGasWallHit hit{-1,-1,0};
    if constexpr (Seen::wallScan)
    {
        if (mobile)
        {
            hit=Seen::wall(s,i,c);
            gas=Seen::sample(s,i,c,cell,hit);
            if constexpr (Seen::sublayerDrag)
                response=particleNearWallMomentumFraction(s,hit);
        }
    }
#endif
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
#if GPU_OPERATOR_THERMAL
            if constexpr (Seen::lift)
            {
                const auto lift=ParticleSaffmanMeiLift::acceleration(s,c,gas,hit,
                    s.pux[i],s.puy[i],s.puz[i],d,rho,mu);
                p.dx+=j*lift.x; p.dy+=j*lift.y; p.dz+=j*lift.z;
            }
#endif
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

#if GPU_OPERATOR_THERMAL
struct MobileExchangeView
{
    enum Field { lambda, decay, heat, seenT, fields };
    GpuReal* dx;
    GpuReal* dy;
    GpuReal* dz;
    GpuReal* slot;
    std::size_t stride;

    __device__ void store(const ExchangeResponse& p) const
    {
        slot[lambda*stride]=p.lambda;
        *dx=p.dx;
        *dy=p.dy;
        *dz=p.dz;
        slot[decay*stride]=p.decay;
        slot[heat*stride]=p.heat;
        slot[seenT*stride]=p.seenT;
    }

    __device__ void load(ExchangeResponse& p) const
    {
        p.lambda=slot[lambda*stride];
        p.dx=*dx;
        p.dy=*dy;
        p.dz=*dz;
        p.decay=slot[decay*stride];
        p.heat=slot[heat*stride];
        p.seenT=slot[seenT*stride];
    }
};

__device__ __forceinline__ MobileExchangeView mobileExchangeView(const DeviceState& s,int i)
{
    return {s.puxOld+i,s.puyOld+i,s.puzOld+i,s.mobileExchangeScratch+i,std::size_t(s.particleCapacity)};
}
#endif

template<class Combine>
__device__ __forceinline__ bool combineExchangeByCell(int c, Combine combine)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    if constexpr (sizeof(GpuReal)!=sizeof(float)) return true;
    constexpr unsigned width=8;
    const unsigned active=__activemask();
    const unsigned peers=__match_any_sync(active,c);
    const unsigned lane=threadIdx.x%warpSize;
    const unsigned self=1u<<lane;
    unsigned group=self;
    #pragma unroll
    for (unsigned size=2;size<=width;size*=2)
    {
        const unsigned tile=((1u<<size)-1u)<<(lane&~(size-1));
        const unsigned joined=tile&peers;
        const unsigned other=joined&~group;
        const unsigned mask=__ballot_sync(active,other!=0);
        if (other) combine(mask,__ffs(other)-1);
        group=joined;
    }
    return !(group&(self-1));
#else
    return true;
#endif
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
#if GPU_OPERATOR_THERMAL
        if constexpr (Seen::wallScan)
            if (mobile) mobileExchangeView(s,i).store(p);
#endif
        const GpuReal m=s.pm[i];
        auto* a=s.particleExchange+ugkp::exchange::stride*c;
        GpuReal sums[8]={};
        GpuReal span=0;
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
                if (l!=0) atomicAdd(a+8,(m/p.decay)*l*l);
            }
        }
        if (p.heat>0)
        {
            const GpuReal h=m*p.heat, q=h*(p.temperature-p.seenT);
            add(4,h); add(5,q);
            if (q<0)
            {
                add(6,-q);
                span=p.seenT-p.temperature;
                if constexpr (!grouped)
                    atomicMax(reinterpret_cast<unsigned long long*>(a+9),
                        static_cast<unsigned long long>(__double_as_longlong(double(span))));
            }
        }
        else if (!drag) continue;
        if constexpr (grouped)
        {
            const bool leader=combineExchangeByCell(c,[&](unsigned mask,int other)
            {
                #pragma unroll
                for (int field=0;field<8;++field)
                    sums[field]+=__shfl_sync(mask,sums[field],other);
                span=max(span,__shfl_sync(mask,span,other));
            });
            if (!leader) continue;
            if (drag)
            {
                atomicAdd(a,sums[0]);
                atomicAdd(a+1,sums[1]); atomicAdd(a+2,sums[2]); atomicAdd(a+3,sums[3]);
                if (sums[7]>0) atomicAdd(a+7,sums[7]);
            }
            if (sums[4]>0)
            {
                atomicAdd(a+4,sums[4]); atomicAdd(a+5,sums[5]);
                if (sums[6]>0)
                {
                    atomicAdd(a+6,sums[6]);
                    atomicMax(reinterpret_cast<unsigned*>(a+9),__float_as_uint(float(span)));
                }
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
    const GpuReal x=a[1]*inv, y=a[2]*inv, z=a[3]*inv;
    const GpuReal cg=ugkwp::particleGasHeatCapacity(s,c,volume,
        mg*s.Rgas/clampMin(s.gammaGas-GpuReal(1),OfSmall));
    const GpuReal dT=a[4]>0 ? a[5]/(cg+a[4]) : GpuReal(0);
    const GpuReal heat=dT<0 && a[9]>0
        ? a[6]*clampMin(GpuReal(1)+dT/a[9],GpuReal(0))
        : a[6]+a[4]*clampMin(dT,GpuReal(0));
    const GpuReal work=a[7]+(a[8]-GPU_R(0.5)*mg)*sqr3(x,y,z);
    const GpuReal cost=heat+clampMin(work,GpuReal(0));
    const GpuReal roundoff=GpuReal(32)*std::numeric_limits<GpuReal>::epsilon()*s.rhoE[c];
    const GpuReal available=(s.rhoE[c]-pairedGasEnergyFloor(s,c)-roundoff)*volume-reserved;
    const GpuReal scale=cost>0 ? clampRange(available/cost,GpuReal(0),GpuReal(1)):GpuReal(1);
    a[0]=x; a[1]=y; a[2]=z; a[3]=dT; a[4]=scale;
    s.rhoUx[c]+=rho*(scale*x);
    s.rhoUy[c]+=rho*(scale*y);
    s.rhoUz[c]+=rho*(scale*z);
}

template<class DragModel,class Seen>
__device__ __forceinline__ void advanceMobileExchange
(DeviceState& s,int i,int c,GpuTime dt,const DragModel& model)
{
    ExchangeResponse p{};
#if GPU_OPERATOR_THERMAL
    if constexpr (Seen::wallScan)
    {
        mobileExchangeView(s,i).load(p);
        const auto acceleration=particleExternalAcceleration(s,c);
        p.ex=GpuReal(dt)*acceleration.x;
        p.ey=GpuReal(dt)*acceleration.y;
        p.ez=GpuReal(dt)*acceleration.z;
        if (p.heat>0) p.temperature=clampRange(s.pT[i],s.TpMin,s.TpMax);
    }
    else
#endif
        p=particleExchangeResponse<DragModel,Seen>(s,i,c,dt,model,true);
    const auto* a=s.particleExchange+ugkp::exchange::stride*c;
    const GpuReal scale=a[4];
    const GpuReal ux=s.pux[i],uy=s.puy[i],uz=s.puz[i];
    s.puxOld[i]=ux; s.puyOld[i]=uy; s.puzOld[i]=uz;
    const GpuReal dx=scale*(p.dx+p.lambda*a[0]);
    const GpuReal dy=scale*(p.dy+p.lambda*a[1]);
    const GpuReal dz=scale*(p.dz+p.lambda*a[2]);
    s.pux[i]=(ux+p.ex)+dx; s.puy[i]=(uy+p.ey)+dy; s.puz[i]=(uz+p.ez)+dz;
    const GpuReal theta=s.pTheta[i];
    s.pTheta[i]=theta*clampMin(GpuReal(1)-scale*p.decay,GpuReal(0));
    GpuReal energy=GPU_R(0.5)*((s.pux[i]+ux)*(s.pux[i]-(ux+p.ex))
        +(s.puy[i]+uy)*(s.puy[i]-(uy+p.ey))+(s.puz[i]+uz)*(s.puz[i]-(uz+p.ez)))
        +GPU_R(1.5)*(s.pTheta[i]-theta);
    if (p.heat>0)
    {
        const auto law=ugkwp::ParticleMaterial{s.rhoSolid}.caloric;
        const auto q=ugkwp::boundedParticleExchangeHeat(p.temperature,p.seenT+a[3],
            GpuReal(s.TpMin),GpuReal(s.TpMax),p.heat,law);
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
        GpuEnergy transferred=GpuEnergy(s.pm[i])*energy;
        const bool leader=combineExchangeByCell(c,[&](unsigned mask,int other)
        {
            transferred+=__shfl_sync(mask,transferred,other);
        });
        if (leader) atomicAdd(s.particleExchangeEnergy+c,transferred);
    }
#if GPU_OPERATOR_THERMAL
    advanceParticleEddyClock(s,i,c,dt);
#endif
}

__global__ void settleParticleGasExchangeEnergyKernel(DeviceState* sp)
{
    DeviceState& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    const GpuEnergy q=s.particleExchangeEnergy[c];
    s.rhoE[c]-=q/pairedGasPhysicalVolume(s,c);
    recoverGasPrimitiveCell(s,c);
}

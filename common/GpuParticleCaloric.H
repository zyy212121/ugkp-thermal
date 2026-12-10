#pragma once
#include "GpuPrecisionTypes.H"
#include <cmath>
#if defined(__CUDACC__)
#define UGKWP_PARTICLE_CALORIC_HD __host__ __device__
#else
#define UGKWP_PARTICLE_CALORIC_HD
#endif
namespace ugkwp {


struct ParticleCaloric
{
    GpuReal meltingTemperature=GPU_R(2327), mushyRange=GPU_R(20);
    GpuReal latentHeat=GPU_R(1.16e6), solidCp=GPU_R(1273);
    static constexpr GpuReal liquidMin=GPU_R(2327), liquidMax=GPU_R(4000);
    static constexpr GpuReal liquidSlope=GPU_R(0.0031)/GPU_R(0.101961276);

    UGKWP_PARTICLE_CALORIC_HD static GpuReal liquidCp(GpuReal t)
    {
        t=t<liquidMin?liquidMin:(t>liquidMax?liquidMax:t);
        return (GPU_R(153.5)+GPU_R(0.0031)*(t-liquidMin))/GPU_R(0.101961276);
    }
    UGKWP_PARTICLE_CALORIC_HD GpuReal solidus()const{return meltingTemperature-GPU_R(0.5)*mushyRange;}
    UGKWP_PARTICLE_CALORIC_HD GpuReal liquidus()const{return meltingTemperature+GPU_R(0.5)*mushyRange;}
    UGKWP_PARTICLE_CALORIC_HD GpuReal mushyCp()const
    {
        return GPU_R(0.5)*(solidCp+liquidCp(meltingTemperature))+latentHeat/mushyRange;
    }
    UGKWP_PARTICLE_CALORIC_HD GpuReal specificHeat(GpuReal t)const
    {
        return t<=solidus()?solidCp:(t<liquidus()?mushyCp():liquidCp(t));
    }
    UGKWP_PARTICLE_CALORIC_HD GpuReal enthalpyDerivative(GpuReal t)const{return specificHeat(t);}
    UGKWP_PARTICLE_CALORIC_HD GpuReal enthalpy(GpuReal t)const
    {
        const GpuReal ts=solidus(),tl=liquidus();
        if(t<=ts)return solidCp*t;
        if(t<=tl)return solidCp*ts+mushyCp()*(t-ts);
        GpuReal h=solidCp*ts+mushyCp()*mushyRange;
        GpuReal lo=tl;
        if(lo<liquidMin)
        {
            const GpuReal hi=t<liquidMin?t:liquidMin;
            h+=liquidCp(liquidMin)*(hi-lo);
            lo=hi;
        }
        if(lo<liquidMax)
        {
            const GpuReal hi=t<liquidMax?t:liquidMax;
            h+=GPU_R(0.5)*(liquidCp(lo)+liquidCp(hi))*(hi-lo);
            lo=hi;
        }
        return h+liquidCp(liquidMax)*(t-lo);
    }
    UGKWP_PARTICLE_CALORIC_HD GpuReal enthalpyIncrement(GpuReal t,GpuReal deltaT)const
    {
        if(deltaT==0)return 0;
        const bool reverse=deltaT<0;
        const GpuReal ts=solidus(),tl=liquidus();
        const GpuReal cuts[4]={ts,tl,liquidMin,liquidMax};
        GpuReal remaining=reverse?-deltaT:deltaT,total=0;
        for(int segment=0;segment<5 && remaining>0;++segment)
        {
            GpuReal width=remaining,next=t;
            for(int k=0;k<4;++k)
            {
                const GpuReal distance=reverse?t-cuts[k]:cuts[k]-t;
                if(distance>0 && distance<=width){width=distance;next=cuts[k];}
            }
            GpuReal cp;
            if(t<ts || (reverse && t==ts))cp=solidCp;
            else if(t<tl || (reverse && t==tl))cp=mushyCp();
            else
            {
                cp=liquidCp(t);
                const bool linear=reverse?(t>liquidMin && t<=liquidMax):(t>=liquidMin && t<liquidMax);
                if(linear)cp+=(reverse?GPU_R(-0.5):GPU_R(0.5))*liquidSlope*width;
            }
            total+=width*cp;
            remaining-=width;
            if(next!=t)
            {
                const GpuReal error=reverse?((t-width)-next):((next-width)-t);
                remaining-=error;
            }
            t=next;
        }
        return reverse?-total:total;
    }
    UGKWP_PARTICLE_CALORIC_HD GpuReal temperature(GpuReal h)const
    {
        const GpuReal ts=solidus(),tl=liquidus(),hs=solidCp*ts,hl=hs+mushyCp()*mushyRange;
        if(h<=hs)return h/solidCp;
        if(h<=hl)return ts+(h-hs)/mushyCp();
        GpuReal lo=tl,base=hl;
        if(lo<liquidMin)
        {
            const GpuReal end=base+liquidCp(liquidMin)*(liquidMin-lo);
            if(h<=end)return lo+(h-base)/liquidCp(liquidMin);
            base=end;lo=liquidMin;
        }
        if(lo<liquidMax)
        {
            const GpuReal cp=liquidCp(lo);
            const GpuReal end=base+GPU_R(0.5)*(cp+liquidCp(liquidMax))*(liquidMax-lo);
            if(h<=end)
            {
                const GpuReal d=h-base;
                return lo+GPU_R(2)*d/(cp+std::sqrt(cp*cp+GPU_R(2)*liquidSlope*d));
            }
            base=end;lo=liquidMax;
        }
        return lo+(h-base)/liquidCp(liquidMax);
    }
};
}
#undef UGKWP_PARTICLE_CALORIC_HD

#pragma once
#include "GpuWallInterfaceHeat.H"

#ifdef __CUDACC__
#define UGKP_OWNER_HEAT_HD __host__ __device__
#else
#define UGKP_OWNER_HEAT_HD
#endif

namespace Foam::gpuThermal {

struct OwnerWallResistance
{
    GpuReal halfCell;
    GpuReal effusivity;

    UGKP_OWNER_HEAT_HD static GpuReal meanShape(GpuReal x)
    {
        if (x < (sizeof(GpuReal)==4 ? GPU_R(0.25) : GPU_R(0.01)))
        {
            return GPU_R(1) + x*(GPU_R(-1./6) + x*(GPU_R(1./30)
                 + x*(GPU_R(-1./168) + x*(GPU_R(1./1080) - x*GPU_R(1./7920)))));
        }
        const GpuReal eta=std::sqrt(x);
        return std::sqrt(wallInterfacePi)*std::erf(eta)/eta + std::expm1(-x)/x;
    }

    UGKP_OWNER_HEAT_HD GpuReal resistance(GpuTime age, GpuTime diffusionTime) const
    {
        if (age <= diffusionTime/GpuTime(36))
        {
            const GpuReal s=std::sqrt(GpuReal(age/diffusionTime));
            return halfCell*s*(std::sqrt(wallInterfacePi)-s);
        }
        return halfCell*meanShape(GpuReal(diffusionTime/age));
    }

    UGKP_OWNER_HEAT_HD static GpuReal logRemainder(GpuReal x)
    {
        if (std::fabs(x) < (sizeof(GpuReal)==4 ? GPU_R(.25) : GPU_R(.015625)))
        {
            const GpuReal z=x/(GPU_R(2)+x), z2=z*z;
            return z*(GPU_R(2)*z2*(GPU_R(1./3)+z2*(GPU_R(.2)
                 + z2*(GPU_R(1./7)+z2*GPU_R(1./9))))-x);
        }
        return wallInterfaceLog1pMinusX(x);
    }

    UGKP_OWNER_HEAT_HD GpuReal earlyIntegral
    (GpuTime t0,GpuTime t1,GpuReal series,GpuTime scale) const
    {
        const GpuReal a=GpuReal(std::sqrt(t0)/scale);
        const GpuReal du=GpuReal((t1-t0)/((std::sqrt(t0)+std::sqrt(t1))*scale));
        const GpuReal r=series/halfCell;
        const GpuReal p=GPU_R(.5)*std::sqrt(wallInterfacePi)+std::sqrt(GPU_R(.25)*wallInterfacePi+r);
        const GpuReal q=r/p;
        const GpuReal x=du/(p-a);
        const GpuReal factor=GPU_R(2)*GpuReal(scale)*effusivity;
        if (q==0) return -factor*std::log1p(-x);
        const GpuReal y=du/(a+q);
        return factor/(p+q)*(a*(x+y)-p*logRemainder(-x)-q*logRemainder(y));
    }

    UGKP_OWNER_HEAT_HD GpuReal gaussPair
    (GpuTime t,GpuTime step,GpuTime scale2,GpuReal series) const
    {
        return GPU_R(1)/(series+resistance(t-step,scale2))
             + GPU_R(1)/(series+resistance(t+step,scale2));
    }

    UGKP_OWNER_HEAT_HD GpuReal wideIntegral
    (GpuTime a,GpuTime b,GpuReal series,GpuTime scale,GpuTime scale2) const
    {
        const GpuTime cutoff=scale2/GpuTime(36);
        GpuReal sum=0;
        if (a<cutoff)
        {
            const GpuTime end=b<cutoff ? b : cutoff;
            sum=earlyIntegral(a,end,series,scale);
            a=end;
        }
        while (a<b)
        {
            const GpuTime stop=a*(sizeof(GpuReal)==4 ? 1.5 : 1.05);
            const GpuTime end=b<stop ? b : stop;
            if (!(end>a)) return std::numeric_limits<GpuReal>::quiet_NaN();
            const GpuTime half=GpuTime(.5)*(end-a);
            const GpuTime mid=a+half;
            sum+=GpuReal(half)*(
                GPU_R(.652145154862546143)*gaussPair(mid,half*.339981043584856265,scale2,series)
              + GPU_R(.347854845137453857)*gaussPair(mid,half*.861136311594052575,scale2,series));
            a=end;
        }
        return sum;
    }

    UGKP_OWNER_HEAT_HD GpuReal conductanceIntegral
    (GpuReal area,GpuReal areaScale,GpuTime a,GpuTime b,GpuReal series) const
    {
        if (!(b>a) || area==0) return GpuReal(0);
        const GpuTime scale=GpuTime(halfCell)*effusivity;
        const GpuTime scale2=scale*scale;
        const GpuTime dt=b-a;
        const GpuReal integral=dt<=a*(sizeof(GpuReal)==4 ? .001 : 1.e-7)
            ? GpuReal(dt)/(series+resistance(a+GpuTime(.5)*dt,scale2))
            : wideIntegral(a,b,series,scale,scale2);
        return areaScale*area*integral;
    }
};

}
#undef UGKP_OWNER_HEAT_HD

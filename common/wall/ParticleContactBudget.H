#pragma once
#include "../GpuPrecisionTypes.H"
#include <cmath>

#ifdef __CUDACC__
#define UGKP_CONTACT_HD __host__ __device__
#else
#define UGKP_CONTACT_HD
#endif

namespace ugkp { namespace contact {

struct Velocity {
    GpuReal x,y,z;
    UGKP_CONTACT_HD Velocity minus(Velocity v) const {return {x-v.x,y-v.y,z-v.z};}
    UGKP_CONTACT_HD GpuReal norm2() const {return x*x+y*y+z*z;}
};

// Preserve the published interface-to-cell temperature jump while pending
// heat changes the owner cell between two solid solves.
UGKP_CONTACT_HD inline GpuReal interfaceTemperature(
    GpuReal publishedFace,GpuReal publishedOwner,GpuReal currentOwner)
{
    return publishedFace+(currentOwner-publishedOwner);
}

UGKP_CONTACT_HD inline GpuReal lensConductance(
    GpuReal radius,GpuReal gap,GpuReal minimumGap,GpuReal conductivity,GpuReal ratio)
{
    const GpuReal centre=radius+gap;
    if (centre>=ratio*radius) return 0;
    const GpuReal annulus=(ratio*ratio-GpuReal(1))*radius*radius;
    const GpuReal outer=annulus/(centre+std::sqrt(centre*centre-annulus));
    const GpuReal inner=std::fmax(gap,minimumGap);
    if (outer<=inner) return 0;
    const GpuReal twoPi=GPU_R(6.283185307179586476925286766559);
    // log1p retains a positive thin annulus at the edge of the contact patch.
    return twoPi*conductivity*(centre*std::log1p((outer-inner)/inner)-(outer-inner));
}

struct LensMaterial {
    GpuReal conductivity=0,capacity=0;
    template<class Table>
    static GpuReal minimum(const Table& t){
        if(t.constant)return GpuReal(t.constantValue);
        GpuReal v=GPU_REAL_MAX;
        for(int i=0;i<t.count;++i)if(t.values[i]<v)v=GpuReal(t.values[i]);
        return v;
    }
    template<class Table>
    static LensMaterial bounds(const Table* t){
        return {minimum(t[2]),minimum(t[0])*minimum(t[1])};
    }
};

// Limit both the gradient jump and the owner's sensible temperature rise.
// Half of the temperature span is reserved for the other coupled fluxes.
UGKP_CONTACT_HD inline GpuReal lensConductanceLimit(GpuReal area, GpuReal delta,
    GpuReal volume,LensMaterial material,GpuReal dt,int rowsPerOwner,int sourcesPerRow)
{
    const GpuReal g=area*delta*material.conductivity;
    const GpuReal capacity=volume*material.capacity;
    return GpuReal(.5)*g/(GpuReal(sourcesPerRow)*(GpuReal(1)+g*dt*GpuReal(rowsPerOwner)/capacity));
}
}}
#undef UGKP_CONTACT_HD

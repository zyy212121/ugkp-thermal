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

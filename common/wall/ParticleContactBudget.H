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

struct Constraint {
    Velocity velocity;
    GpuReal heat;
};

// The pool law sets a trial direction and speed. Only remove an excess in the wall frame.
UGKP_CONTACT_HD inline Constraint constrain(Velocity candidate,Velocity wall,Velocity trial,bool release)
{
    const GpuReal available=candidate.minus(wall).norm2();
    if(!release)return {wall,GpuReal(.5)*available};
    const Velocity v=trial.minus(wall);
    const GpuReal requested=v.norm2();
    if(requested>available){
        const GpuReal scale=std::sqrt(available/requested);
        trial={wall.x+scale*v.x,wall.y+scale*v.y,wall.z+scale*v.z};
    }
    const GpuReal loss=available-trial.minus(wall).norm2();
    return {trial,loss<0 ? GpuReal(0) : GpuReal(.5)*loss};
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

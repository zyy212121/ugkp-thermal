#pragma once
#include <cmath>
#include <limits>

#if defined(__CUDACC__)
#define UGKP_INTERIOR_HD __host__ __device__
#else
#define UGKP_INTERIOR_HD
#endif

namespace ugkp { namespace particleTracking {
struct InteriorBounds
{
    double x0, x1, y0, y1, z0, z1;
    UGKP_INTERIOR_HD bool contains(double x,double y,double z) const
    {
        return x0<x && x<x1 && y0<y && y<y1 && z0<z && z<z1;
    }
};

template<class S>
UGKP_INTERIOR_HD InteriorBounds buildInteriorBounds(const S& s,int c)
{
    const int start=s.cellPlaneStart[c], count=s.cellPlaneCount[c];
    if(count<=0 || !(s.cellLength[c]>0.) || !std::isfinite(s.cellLength[c])) return {};
    const double x=s.Cx[c], y=s.Cy[c], z=s.Cz[c];
    double hx=std::numeric_limits<double>::infinity(),hy=hx,hz=hx;
    for(int i=0;i<count;++i)
    {
        const int p=start+i;
        const double a=s.planeNx[p],b=s.planeNy[p],n=s.planeNz[p],d=s.planeD[p];
        const double slack=d-(a*x+b*y+n*z);
        if(!(slack>0.) || !std::isfinite(slack)) return {};
        if(a!=0.) hx=std::fmin(hx,slack/std::fabs(a));
        if(b!=0.) hy=std::fmin(hy,slack/std::fabs(b));
        if(n!=0.) hz=std::fmin(hz,slack/std::fabs(n));
    }
    const double mx=std::fabs(x)+hx,my=std::fabs(y)+hy,mz=std::fabs(z)+hz;
    if(!std::isfinite(mx)||!std::isfinite(my)||!std::isfinite(mz)) return {};
    double scale=1.;
    for(int i=0;i<count;++i)
    {
        const int p=start+i;
        const double a=s.planeNx[p],b=s.planeNy[p],n=s.planeNz[p],d=s.planeD[p];
        const double magnitude=std::fabs(a)*mx+std::fabs(b)*my+std::fabs(n)*mz+std::fabs(d);
        const double guard=32.*std::numeric_limits<double>::epsilon()*magnitude+32.*std::numeric_limits<double>::min();
        const double slack=(d-(a*x+b*y+n*z))-guard;
        if(!(slack>0.)) return {};
        const double support=std::fabs(a)*hx+std::fabs(b)*hy+std::fabs(n)*hz;
        if(support>0.) scale=std::fmin(scale,slack/support);
    }
    const InteriorBounds box{std::nextafter(x-hx*scale,x),std::nextafter(x+hx*scale,x),
        std::nextafter(y-hy*scale,y),std::nextafter(y+hy*scale,y),
        std::nextafter(z-hz*scale,z),std::nextafter(z+hz*scale,z)};
    if(!box.contains(x,y,z)) return {};
    for(int i=0;i<count;++i)
    {
        const int p=start+i;
        const double a=s.planeNx[p],b=s.planeNy[p],n=s.planeNz[p],d=s.planeD[p];
        const double u=a>=0.?box.x1:box.x0,v=b>=0.?box.y1:box.y0,w=n>=0.?box.z1:box.z0;
        const double magnitude=std::fabs(a)*mx+std::fabs(b)*my+std::fabs(n)*mz+std::fabs(d);
        const double margin=8.*std::numeric_limits<double>::epsilon()*magnitude+8.*std::numeric_limits<double>::min();
        if(!(a*u+b*v+n*w-d < -margin)) return {};
    }
    return box;
}
}}
#undef UGKP_INTERIOR_HD

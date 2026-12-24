#pragma once
#include <cmath>
#include <limits>

namespace chmt::implicitMaterial {

struct DenseSweep {
    double reference=0,current=0;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    void add(double accepted,double target,double swept){
        if(target==0||accepted==0||(accepted>0)!=(target>0))return;
        reference+=accepted;
        current+=swept*(accepted/target);
    }
};

#if defined(__CUDACC__)
__host__ __device__
#endif
inline double transportedPorosity(double initial,double occupied,double change,
    double baseVolume,double volume,bool dryCongruent,double geometricTolerance,DenseSweep sweep={})
{
    const bool dense=dryCongruent&&initial==0;
    const double mismatch=dense
        ?(change-sweep.reference)/occupied-((volume-baseVolume)-sweep.current)/baseVolume
        :change/occupied-(volume-baseVolume)/baseVolume;
    if(dense&&std::fabs(mismatch)<=geometricTolerance
        &&std::fabs(mismatch)<=std::sqrt(std::numeric_limits<double>::epsilon()))return 0;
    return initial-(1-initial)*mismatch/(volume/baseVolume);
}

}

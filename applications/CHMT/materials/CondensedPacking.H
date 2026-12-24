#pragma once
#include <cmath>
#include <limits>

namespace chmt::implicitMaterial {

// Signed reference and current volumes carried by accepted dense ALE
// transfers. The current volume uses the reconstructed donor on the face,
// not a mass-to-volume conversion with the receiving cell's dilation.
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

// Congruent recession changes the occupied and geometrical volumes by the
// same fraction. A dry dense solid cannot gain pore volume from a difference
// below the mesh conservation resolution. Retain a genuine bulk response,
// an existing pore inventory or an inconsistent geometric change.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline double transportedPorosity(double initial,double occupied,double change,
    double baseVolume,double volume,bool dryCongruent,double geometricTolerance,DenseSweep sweep={})
{
    // Surface removal and bulk conversion are still measured locally.
    // A limited or incomplete transfer carries only its accepted fraction
    // of the face volume, so a geometric mismatch remains observable.
    const bool dense=dryCongruent&&initial==0;
    const double mismatch=dense
        ?(change-sweep.reference)/occupied-((volume-baseVolume)-sweep.current)/baseVolume
        :change/occupied-(volume-baseVolume)/baseVolume;
    if(dense&&std::fabs(mismatch)<=geometricTolerance
        &&std::fabs(mismatch)<=std::sqrt(std::numeric_limits<double>::epsilon()))return 0;
    return initial-(1-initial)*mismatch/(volume/baseVolume);
}

}

#pragma once
#include <cmath>
#include <limits>

namespace chmt::implicitMaterial {

// Congruent recession changes the occupied and geometrical volumes by the
// same fraction. A dry dense solid cannot gain pore volume from a difference
// below the mesh conservation resolution. Retain a genuine bulk response,
// an existing pore inventory or an inconsistent geometric change.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline double transportedPorosity(double initial,double occupied,double change,
    double baseVolume,double volume,bool dryCongruent,double geometricTolerance)
{
    const double dilation=(volume-baseVolume)/baseVolume;
    const double mismatch=change/occupied-dilation;
    if(dryCongruent&&initial==0&&std::fabs(mismatch)<=geometricTolerance
        &&std::fabs(mismatch)<=std::sqrt(std::numeric_limits<double>::epsilon()))return 0;
    return initial-(1-initial)*mismatch/(volume/baseVolume);
}

}

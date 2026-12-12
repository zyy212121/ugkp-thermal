#pragma once

namespace ugkp
{
inline constexpr int spreadEligibleFace = -1;
inline constexpr double spreadLensRatio = 1.4;

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int spreadBlockedFace(int face)
{
    return -2 - face;
}

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr int spreadSourceFace(int marker)
{
    return marker < spreadEligibleFace ? -2 - marker : -1;
}

#ifdef __CUDACC__
template<class State>
__device__ __forceinline__ bool sameSpreadWall(const State& s, int marker, int face)
{
    const int source = spreadSourceFace(marker);
    if (source < 0 || source >= s.nFaces || face < 0 || face >= s.nFaces) return false;
    if (source == face) return true;
    return double(s.Sfx[source])*s.Sfx[face] + double(s.Sfy[source])*s.Sfy[face]
         + double(s.Sfz[source])*s.Sfz[face] > 0;
}

template<class State>
__device__ __noinline__ void recordRejectedImpact
(
    const State& s, int i, bool repeated,
    double ux, double uy, double uz, double wx, double wy, double wz
)
{
    auto* totals = s.rejectedImpactTotals;
    if (!totals) return;
    const double m = s.pm[i];
    const double ix = m*(ux-s.pux[i]);
    const double iy = m*(uy-s.puy[i]);
    const double iz = m*(uz-s.puz[i]);
    const double loss = 0.5*(ix*((ux-wx)+(s.pux[i]-wx))
                           + iy*((uy-wy)+(s.puy[i]-wy))
                           + iz*((uz-wz)+(s.puz[i]-wz)));
    const double work = -(ix*wx + iy*wy + iz*wz);
    atomicAdd(totals + (repeated ? 1 : 0), 1.0);
    if (ix != 0) atomicAdd(totals+2, ix);
    if (iy != 0) atomicAdd(totals+3, iy);
    if (iz != 0) atomicAdd(totals+4, iz);
    if (loss != 0) atomicAdd(totals+5, loss);
    if (work != 0) atomicAdd(totals+6, work);
}
#endif
}

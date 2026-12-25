#pragma once

namespace ugkwp::gaswall
{
enum class WallFamily : int
{
    LowRe = 0,
    WallFunction = 1,
    BoundaryLayer = 2,
    CompressibleWallFunction = 4
};

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr int canonicalWallTreatment(int treatment)
{
    return treatment == int(WallFamily::CompressibleWallFunction)
        ? int(WallFamily::WallFunction) : treatment;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool usesAlgebraicWallFunction(int treatment)
{
    return canonicalWallTreatment(treatment) == int(WallFamily::WallFunction);
}

// Applicable to a physical boundary face, never to a cell or an interior face.
template<class State>
#if defined(__CUDACC__)
__host__ __device__
#endif
inline WallFamily faceTreatment(const State& s,int face)
{
    return WallFamily(s.sstBoundaryTreatment[face-s.nInternalFaces]);
}
template<class State>
#if defined(__CUDACC__)
__host__ __device__
#endif
inline bool algebraicFace(const State& s,int face)
{
    return faceTreatment(s,face)==WallFamily::WallFunction;
}
}

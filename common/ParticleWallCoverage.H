#pragma once

namespace ugkp
{
inline constexpr double defaultWallMaximumCoverage = 0.547;
inline constexpr double defaultWallAcceptanceCoverage = 0.547;

template<class Real>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Real wallContactAcceptance(Real occupiedFraction, Real threshold)
{
    if (!(occupiedFraction < threshold)) return Real(0);
    if (occupiedFraction <= Real(0)) return Real(1);
    return Real(1) - occupiedFraction/threshold;
}

// A solid impact needs one exposed point. Liquid spreading needs room
// for a footprint. Both phases make exactly one contact decision.
template<class Real>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Real wallImpactAcceptance(Real occupiedFraction, Real liquidThreshold, bool solidImpact)
{
    if (solidImpact) return wallContactAcceptance(occupiedFraction, Real(1));
    const Real u = wallContactAcceptance(occupiedFraction, liquidThreshold);
    const Real x = Real(1) - u;
    const Real fit = Real(1) + x*(Real(0.812) + x*(Real(0.437282)
                  + x*(Real(0.980000) - x*Real(2.196485))));
    return (u*u*u)*fit;
}

template<class Real>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Real wallBareFraction(Real occupiedArea, Real faceArea)
{
    return occupiedArea < faceArea ? Real(1) - occupiedArea/faceArea : Real(0);
}

template<class Real>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Real wallLensAreaScale(Real occupiedArea, Real projectedArea, Real faceArea)
{
    const Real bare = wallBareFraction(occupiedArea, faceArea);
    return projectedArea > faceArea ? bare*(faceArea/projectedArea) : bare;
}

template<class Real>
#ifdef __CUDACC__
__host__ __device__
#endif
inline Real wallContactAreaScale(Real representedArea, Real faceArea, Real limit)
{
    const Real maximumArea = limit*faceArea;
    return representedArea > maximumArea ? maximumArea/representedArea : Real(1);
}
}

#pragma once
#include "MixtureThermo.H"
#include "../ParticleWallCoverage.H"
namespace ugkwp {


// A bare candidate face (zero represented area) still uses this wall-area model.
template<class State>
UGKWP_GAS_HD inline bool wallUsesContactArea(const State& s, int f) noexcept
{
    return f >= s.nInternalFaces && f < s.nFaces && s.particleStuckModelConfigured
        && s.particlesMayBePresent && s.particleStuckCandidateMask
        && s.particleStuckCandidateMask[f];
}

template<class Real>
UGKWP_GAS_HD inline bool wallHeatExposedFraction
(Real faceArea,Real occupiedArea,Real& exposed) noexcept
{
    if(!gasFinite(faceArea)||!gasFinite(occupiedArea)
        ||!(faceArea>Real(0))||occupiedArea<Real(0))return false;
    exposed=ugkp::wallBareFraction(occupiedArea,faceArea);
    return true;
}
}

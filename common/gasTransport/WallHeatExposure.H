#pragma once
#include "MixtureThermo.H"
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
(Real faceArea,Real representedContactArea,Real contactAreaScale,Real& exposed) noexcept
{
    if(!gasFinite(faceArea)||!gasFinite(representedContactArea)||!gasFinite(contactAreaScale)
        ||!(faceArea>Real(0))||representedContactArea<Real(0)
        ||!(contactAreaScale>Real(0))||contactAreaScale>Real(1))return false;
    const Real occupied=representedContactArea*contactAreaScale;
    if(!gasFinite(occupied)||occupied<Real(0))return false;
    const Real fraction=Real(1)-occupied/faceArea;
    exposed=fraction<Real(0)?Real(0):(fraction>Real(1)?Real(1):fraction);
    return true;
}
}

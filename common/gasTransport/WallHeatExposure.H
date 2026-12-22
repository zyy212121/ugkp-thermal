#pragma once
#include "MixtureThermo.H"
#include "GasStateView.H"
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

template<class State, class = void> struct HasBoundaryHeatPower : std::false_type {};
template<class State> struct HasBoundaryHeatPower<State,
    std::void_t<decltype(std::declval<State>().boundaryHeatPower)>> : std::true_type {};

template<class State>
UGKWP_GAS_HD inline bool usesExplicitWallHeat(const State& s, int f)
{
    if (!wallUsesContactArea(s, f) || s.riemannBoundaryKind[f] != 2
        || (s.facePeriodicPair && s.facePeriodicPair[f] >= 0)) return false;
    if (gasBoundaryLayerFaceSlot(s, f) >= 0)
        return GasStateTraits<State>::speciesCount == 1 && !mixtureGasActive(s)
            && s.gasBoundaryLayerModel.config.model == gaswall::BoundaryLayerModel::EquilibriumOde;
    const auto& projection = s.gasBoundaryLayerModel.conservative;
    if (projection.enabled && projection.faceSlot[f] >= 0)
        return !projection.active[projection.faceSlot[f]];
    return true;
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

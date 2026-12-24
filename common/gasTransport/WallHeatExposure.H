#pragma once
#include "MixtureThermo.H"
#include "GasBoundaryLayerState.H"
#include "GasPoreGeometry.H"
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
    return wallUsesContactArea(s, f) && s.riemannBoundaryKind[f] == 2
        && (!s.facePeriodicPair || s.facePeriodicPair[f] < 0);
}

template<class State,class Real>
UGKWP_GAS_HD inline Real exposedWallEnergyFlux(const State& s,int face,Real heat)
{
    if(gasBoundaryLayerFaceSlot(s,face)<0)return heat;
    return heat+gasFaceAperture(s,face)*s.gasPhiRhoE[face];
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

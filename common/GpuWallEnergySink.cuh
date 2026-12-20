#pragma once
#include <type_traits>
#include <utility>
#include "gasTransport/GasPoreGeometry.H"
#include "gasTransport/GasResidentInterval.H"
#include "gasTransport/GasBoundaryLayerState.H"
#include "gasTransport/PositiveInventory.H"
#include "gasTransport/WallHeatExposure.H"

template<class State, class = void> struct HasBoundaryHeatPower : std::false_type {};
template<class State> struct HasBoundaryHeatPower<State,
    std::void_t<decltype(std::declval<State>().boundaryHeatPower)>> : std::true_type {};

template<class State,class Vector>
__device__ __forceinline__ void storeBoundaryShear(const State& s,int f,int kind,
    const Vector& traction,const Vector& n)
{
    if constexpr (HasBoundaryHeatPower<State>::value)
        if (kind==2 && s.boundaryShear)
        {
            const auto x=traction.y*n.z-traction.z*n.y;
            const auto y=traction.z*n.x-traction.x*n.z;
            const auto z=traction.x*n.y-traction.y*n.x;
            s.boundaryShear[f-s.nInternalFaces]=sqrt(x*x+y*y+z*z);
        }
}

// ODE and projected faces supply a complete conservative exchange of their own.
template<class State>
__device__ __forceinline__ bool usesExplicitWallHeat(const State& s, int f)
{
    if (!ugkwp::wallUsesContactArea(s, f) || s.riemannBoundaryKind[f] != 2
        || (s.facePeriodicPair && s.facePeriodicPair[f] >= 0)
        || ugkwp::gasBoundaryLayerFaceSlot(s, f) >= 0) return false;
    const auto& projection = s.gasBoundaryLayerModel.conservative;
    if (projection.enabled && projection.faceSlot[f] >= 0)
        return !projection.active[projection.faceSlot[f]];
    return true;
}

template<class State, class Real>
__device__ __forceinline__ void publishLimitedGasWallEnergy(State& s, int f, Real scale)
{
    if constexpr (HasBoundaryHeatPower<State>::value)
    {
        if (f < s.nInternalFaces) return;
        const bool ledger = s.wallEnergy.gasWallFlux != nullptr;
        if (usesExplicitWallHeat(s, f))
        {
            auto& heat = s.boundaryHeatPower[f - s.nInternalFaces];
            if (scale != Real(1)) heat = ugkwp::scaleInventoryFlux(heat, scale);
            if (ledger) s.wallEnergy.gasWallFlux[f] = heat;
        }
        else if (ledger)
        {
            s.wallEnergy.gasWallFlux[f] = s.gasBoundaryKind[f] == 2
              ? ugkwp::gasFaceAperture(s, f)*s.gasPhiRhoE[f] : Real(0);
        }
    }
}

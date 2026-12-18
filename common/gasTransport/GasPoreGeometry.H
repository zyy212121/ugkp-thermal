#pragma once
#include "GasModel.H"
#include <type_traits>
#include <utility>

namespace ugkwp
{
template<class State, class = void> struct GasOwnsPoreVolume : std::false_type {};
template<class State> struct GasOwnsPoreVolume<State, std::void_t<
    decltype(std::declval<State>().epsGPrev), decltype(std::declval<State>().particlesMayBePresent)>>
    : std::true_type {};
template<class State, class = void> struct GasBorrowsPoreVolume : std::false_type {};
template<class State> struct GasBorrowsPoreVolume<State,
    std::void_t<decltype(std::declval<State>().gasVolumeFraction)>> : std::true_type {};

template<class State> using PoreReal = std::decay_t<decltype(std::declval<State>().rho[0])>;

template<class State>
UGKWP_GAS_HD inline const PoreReal<State>* gasPoreFractions(const State& s)
{
    if constexpr (GasOwnsPoreVolume<State>::value) return s.particlesMayBePresent ? s.epsGPrev : nullptr;
    else if constexpr (GasBorrowsPoreVolume<State>::value) return s.gasVolumeFraction;
    else return nullptr;
}

template<class State>
UGKWP_GAS_HD inline bool gasUsesPoreVolume(const State& s) { return gasPoreFractions(s)!=nullptr; }

template<class State>
UGKWP_GAS_HD inline PoreReal<State> gasCellAperture(const State& s, int c)
{
    const auto* a=gasPoreFractions(s);
    return a ? a[c] : PoreReal<State>(1);
}

// Bind the opening to the incoming conserved state. A periodic face and its
// partner use one canonical interpolation, as do the two sides of an inner face.
template<class State>
UGKWP_GAS_HD inline PoreReal<State> gasFaceAperture(const State& s, int f)
{
    using R = PoreReal<State>;
    const auto* a=gasPoreFractions(s);
    if (!a) return R(1);
    int peer=-1;
    if (f>=s.nInternalFaces && s.facePeriodicPair)
    {
        peer=s.facePeriodicPair[f];
        if (peer>=s.nInternalFaces && peer<s.nFaces && peer<f)
        {
            const int other=f;
            f=peer;
            peer=other;
        }
    }
    const int own=s.faceOwner[f];
    const int nei=peer>=s.nInternalFaces && peer<s.nFaces ? s.faceOwner[peer] : s.faceNeighbour[f];
    if (nei<0 || nei>=s.nCells) return a[own];
    const R w=s.faceWeight[f];
    return w*a[own]+(R(1)-w)*a[nei];
}

template<class State>
UGKWP_GAS_HD inline void balanceFullAreaWallPressure(const State& s,int f,PoreReal<State> opening)
{
    using R=PoreReal<State>;
    if (opening==R(1)) return;
    const R correction=(R(1)-opening)*s.p[s.faceOwner[f]]/opening;
    s.gasPhiRhoUx[f]-=correction*s.Sfx[f];
    s.gasPhiRhoUy[f]-=correction*s.Sfy[f];
    s.gasPhiRhoUz[f]-=correction*s.Sfz[f];
}
}

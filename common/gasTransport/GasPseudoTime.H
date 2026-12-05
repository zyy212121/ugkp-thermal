#pragma once
#include "GasResidentInterval.H"
#ifdef __CUDACC__
#include "SteadyFluxRoundoff.cuh"
#endif
#include <type_traits>
#include <utility>

#if defined(__CUDACC__)
#define UGKWP_PSEUDO_TIME_HD __host__ __device__
#else
#define UGKWP_PSEUDO_TIME_HD
#endif

namespace ugkwp
{

template<class State, class = void> struct HasGasPseudoTime : std::false_type {};
template<class State> struct HasGasPseudoTime<State, std::void_t<
    decltype(std::declval<const State&>().gasPseudoDt),
    decltype(std::declval<const State&>().gasPseudoReferenceDt)>> : std::true_type {};

template<class State, class Time>
UGKWP_PSEUDO_TIME_HD inline Time gasCellTimeStep(const State& s, int cell, Time dt)
{
    dt=gasResidentStepDt(s,dt);
    if constexpr (HasGasPseudoTime<State>::value)
        if (s.gasPseudoDt)

            return dt * Time(s.gasPseudoDt[cell] / s.gasPseudoReferenceDt);
    return dt;
}

template<class State, class = void> struct HasGasSteadyTime : std::false_type {};
template<class State> struct HasGasSteadyTime<State, std::void_t<
    decltype(std::declval<const State&>().gasSteadyMode),
    decltype(std::declval<const State&>().gasSteadyBoundaryTime)>> : std::true_type {};



template<class State, class = void> struct HasGasFrozenBoundaryTime : std::false_type {};
template<class State> struct HasGasFrozenBoundaryTime<State, std::void_t<
    decltype(std::declval<const State&>().gasSteadyBoundaryFrozen),
    decltype(std::declval<const State&>().gasSteadyBoundaryTime)>> : std::true_type {};

template<class State, class Time>
UGKWP_PSEUDO_TIME_HD inline Time gasStageTime(const State& s, Time time)
{
    if constexpr (HasGasFrozenBoundaryTime<State>::value)
    {
        if (s.gasSteadyBoundaryFrozen) return Time(s.gasSteadyBoundaryTime);
    }
    else if constexpr (HasGasSteadyTime<State>::value)
        if (s.gasSteadyMode) return Time(s.gasSteadyBoundaryTime);
    return time;
}
}
#undef UGKWP_PSEUDO_TIME_HD

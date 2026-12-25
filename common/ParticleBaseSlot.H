#pragma once
#include <type_traits>
#if defined(__CUDACC__)
#define UGKP_BASE_SLOT_HD __host__ __device__
#else
#define UGKP_BASE_SLOT_HD
#endif

namespace ugkp {

// A null map denotes physical cell order. Older backends only have that layout.
UGKP_BASE_SLOT_HD inline int particleDirectorySlot(const int* map, int position)
{
    return map ? map[position] : position;
}
namespace particleBaseDetail {
template<class State>
UGKP_BASE_SLOT_HD inline auto index(const State& state, int)
    -> decltype(state.preBaseParticleIndex)
{
    return state.preBaseParticleIndex;
}
template<class State>
UGKP_BASE_SLOT_HD inline const int* index(const State&, long)
{
    return nullptr;
}
}
template<class State>
UGKP_BASE_SLOT_HD inline int* particleSlotScratch(const State& s)
{
    if constexpr (std::is_same_v<decltype(s.compactPStatus),int*>)
        return s.compactPStatus;
    else
        return s.particleSlotScratch;
}
template<class State>
UGKP_BASE_SLOT_HD inline auto particleMass(const State& s,int slot)
{
    return s.reception.injectionMassOnly ? s.injectionParcelMass : s.pm[slot];
}
template<class State>
UGKP_BASE_SLOT_HD inline int particleBaseSlot(const State& state, int position)
{
    return particleDirectorySlot(particleBaseDetail::index(state, 0), position);
}

template<class State>
UGKP_BASE_SLOT_HD inline int particleCellCount(const State& s, int cell)
{
    return s.cellParticleOffset[cell + 1] - s.cellParticleOffset[cell];
}

template<class State>
UGKP_BASE_SLOT_HD inline int particleBaseCount(const State& s, int cell)
{
    return s.preBaseCellOffset[cell + 1] - s.preBaseCellOffset[cell];
}

template<class State>
UGKP_BASE_SLOT_HD inline int particleDirectoryCount(const State& s, int cell, int directory)
{
    if (!directory) return particleCellCount(s,cell);
    return particleBaseCount(s,cell) + (directory == 2 ? 0 : particleCellCount(s,cell));
}

template<class State>
UGKP_BASE_SLOT_HD inline int particleCellSlot(const State& s, int cell, int position)
{
    return s.sortedParticleIndex[s.cellParticleOffset[cell] + position];
}

template<class State>
UGKP_BASE_SLOT_HD inline int particleSplitSlot(const State& s, int cell, int position)
{
    const int count = particleBaseCount(s, cell);
    return position < count ? particleBaseSlot(s, s.preBaseCellOffset[cell] + position)
        : particleCellSlot(s, cell, position - count);
}
}
#undef UGKP_BASE_SLOT_HD

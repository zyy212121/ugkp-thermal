#pragma once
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
UGKP_BASE_SLOT_HD inline int particleBaseSlot(const State& state, int position)
{
    return particleDirectorySlot(particleBaseDetail::index(state, 0), position);
}
}
#undef UGKP_BASE_SLOT_HD

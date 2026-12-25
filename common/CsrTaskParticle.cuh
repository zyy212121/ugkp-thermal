#pragma once
#include "ParticleBaseSlot.H"

template<bool Compact = false>
__device__ __forceinline__ int csrTaskParticle(const DeviceState& s, const CsrReductionTask& t, const int pos)
{
    if (t.source == CsrReductionTaskSource::splitLogical)
        return ugkp::particleSplitSlot(s, t.cell, pos);
    if (t.source == CsrReductionTaskSource::splitBaseDirect)
        return ugkp::particleBaseSlot(s, pos);
    return Compact ? pos : s.sortedParticleIndex[pos];
}

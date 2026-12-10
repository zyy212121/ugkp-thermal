#pragma once
#include "ParticleBaseSlot.H"

template<bool Compact = false>
__device__ __forceinline__ int csrTaskParticle(const DeviceState& s, const CsrReductionTask& t, const int pos)
{
    if (t.source == static_cast<int>(CsrReductionTaskSource::splitLogical))
    {
        const int base = s.preBaseCellOffset[t.cell], count = s.preBaseCellOffset[t.cell+1] - base;
        return pos < count ? ugkp::particleBaseSlot(s, base + pos)
            : s.sortedParticleIndex[s.cellParticleOffset[t.cell] + pos - count];
    }
    if (t.source == static_cast<int>(CsrReductionTaskSource::splitBaseDirect)) return ugkp::particleBaseSlot(s, pos);
    return Compact ? pos : s.sortedParticleIndex[pos];
}

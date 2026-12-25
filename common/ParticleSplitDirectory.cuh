#pragma once

template<class State>
__host__ __device__ inline void resetParticleSplitDirectory(State& s)
{
    s.useSplitPreDirectory = 0;
    s.preInjectionSegmentActive = 0;
}

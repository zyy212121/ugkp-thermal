#pragma once
#include "GpuParticleExecutionContext.H"

template<class State,class Submit>
int launchCsrConditional(State* s,Submit&& submit) {
    return submit(ugkp::gpu::particleRecordingStream(s),s->csrHeavyReductionEnabled!=0);
}

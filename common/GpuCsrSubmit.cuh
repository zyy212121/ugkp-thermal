#pragma once
#include "GpuParticleExecutionContext.H"

template<class State,class Submit>
int launchCsrConditional(State* s,int,int,int,int,Submit&& submit) {
    return submit(ugkp::gpu::particleRecordingStream(s),s->csrHeavyReductionEnabled!=0);
}

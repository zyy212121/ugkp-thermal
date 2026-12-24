#pragma once
#include "gpu/ExecutionGraph.cuh"
#include "ParticleSplitDirectory.cuh"
#include "GpuParticleCellLayout.cuh"

namespace ugkp { namespace thermal {
namespace bound_particle_detail {
struct LayoutClock {
    __device__ bool operator()(const DeviceState& state,std::uint64_t& step)const{
        step=state.boundParticleLayoutStep;
        return true;
    }
};
__global__ void prepare(DeviceState* state,const ugkwp::ParticleResidentInterval* interval,
    cudaGraphConditionalHandle initial,cudaGraphConditionalHandle retained){
    if(threadIdx.x||blockIdx.x)return;
    state->particleResidentInterval=*interval;
    const bool run=!diagnostics::hasFatal(state->diagnostics);
    if(run)++state->boundParticleLayoutStep;
    cudaGraphSetConditional(initial,run&&!state->preBaseDirectoryReady);
    cudaGraphSetConditional(retained,run&&state->preBaseDirectoryReady);
}
__global__ void publishMirror(const DeviceState* state,BoundParticleMirror* mirror){
    if(threadIdx.x||blockIdx.x)return;
    *mirror={state->pux,state->preBaseDirectoryReady};
}
}

cudaGraphNode_t appendBoundParticlePhase(void* handle,cudaGraph_t graph,cudaGraphNode_t dependency,
    const ugkwp::ParticleResidentInterval* interval,cudaStream_t stream){
    auto* state=asState(handle);
    if(!state||!interval||!state->borrowedGasFields.all())
        throw std::invalid_argument("bound particle graph requires its owner, gas fields and device clock");
    state->restartHistory.finishRestore();
    using namespace gpu;using namespace executionGraphDetail;
    if(!state->particlesMayBePresent){
        cudaGraphNode_t node=nullptr;
        checked(cudaGraphAddEmptyNode(&node,graph,dependency?&dependency:nullptr,dependency?1:0));return node;
    }
    cudaGraphConditionalHandle initial,retained;
    checked(cudaGraphConditionalHandleCreate(&initial,graph,0,cudaGraphCondAssignDefault));
    checked(cudaGraphConditionalHandleCreate(&retained,graph,0,cudaGraphCondAssignDefault));
    const auto selected=appendRecorded(graph,dependency?std::vector<cudaGraphNode_t>{dependency}:std::vector<cudaGraphNode_t>{},stream,[&]{
        bound_particle_detail::prepare<<<1,1,0,stream>>>(state->deviceState,interval,initial,retained);
    });
    std::vector<cudaGraphNode_t> branches;
    for(int base=0;base<2;++base){
        cudaGraph_t physical=nullptr;
        branches.push_back(addIf(graph,base?retained:initial,{selected},physical));
        const DeviceState saved=*state;
        try{
            state->particleCaptureStream=stream;state->particleCaptureRoot=graph;
            state->preBaseDirectoryReady=base;
            resetParticleSplitDirectory(*state);
            appendRecorded(physical,{},stream,[&]{
                if(submitResidentThermalParticles(state,1.,1.))throw std::runtime_error(lastError);
                finishParticlePhaseInterval<<<1,1,0,stream>>>(state->deviceState);
            });
        }catch(...){*state=saved;throw;}
        *state=saved;
    }
    cudaGraphNode_t completed=nullptr;
    checked(cudaGraphAddEmptyNode(&completed,graph,branches.data(),branches.size()));
    if(!state->csrCellLocalPathEnabled)return completed;
    return appendParticleCellLayout(state,stream,bound_particle_detail::LayoutClock{},graph,completed);
}
int enqueueBoundParticleMirror(void* handle,BoundParticleMirror* output,cudaStream_t stream){
    auto* state=asState(handle);
    if(!state||!output){setLastErrorText("missing bound particle mirror storage");return 1;}
    bound_particle_detail::publishMirror<<<1,1,0,stream>>>(state->deviceState,output);
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess){setLastError("publish bound particle mirror",error);return 1;}return 0;
}
int acceptBoundParticleMirror(void* handle,const BoundParticleMirror& mirror){
    auto* state=asState(handle);
    if(!state){setLastErrorText("missing bound particle mirror owner");return 1;}
    if(mirror.activeVelocity!=state->pux)swapParticleBufferPointersHost(state);
    state->preBaseDirectoryReady=mirror.baseReady;
    resetParticleSplitDirectory(*state);
    state->particleGeometryDirty=false;state->particlePhaseGraphs.submitted=false;return 0;
}
}}

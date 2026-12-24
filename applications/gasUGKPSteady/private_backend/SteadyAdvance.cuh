#pragma once
#include "gpu/AdvanceState.cuh"
namespace {
using ugkp::gpu::AdvanceState;
using ugkp::gpu::AdvanceRequest;
using ugkp::gpu::AdvanceStop;
using ugkp::gpu::SteadyAdvanceControls;

__global__ void selectPseudoStep(DeviceState* physics,AdvanceState* state,
    const AdvanceRequest* request,const double* maximum)
{
    ugkp::gpu::prepareAdvanceStep<false>(physics,state,request,maximum);
}

__global__ void enterPseudoStep(DeviceState* physics,const AdvanceState* state,
    cudaGraphConditionalHandle advance)
{
    cudaGraphSetConditional(advance,state->stop==AdvanceStop::running
        && !ugkp::diagnostics::hasFatal(physics->diagnostics));
}

template<class State>
__global__ void acceptSteadyStep(State* physics,AdvanceState* state,const AdvanceRequest* request,
    ugkp::gpu::AdvanceProgressPoint* progress,SteadyAdvanceControls controls,
    cudaGraphConditionalHandle check,cudaGraphConditionalHandle loop){
    if(threadIdx.x)return;
    const auto* diagnostics=physics->diagnostics;
    ugkp::gpu::commitPhysicalStep<false>(physics,state,request,progress);
    const bool end=state->time>=request->endTime-0.5*state->clockDt;
    const bool due=(state->steps-state->initialSteps)%controls.residualInterval==0;
    const bool measure=!ugkp::diagnostics::hasFatal(diagnostics)&&(due||end);
    cudaGraphSetConditional(check,measure);
    if(!measure)cudaGraphSetConditional(loop,ugkp::gpu::advanceMayContinue(*state,*request,diagnostics));
}
template<class Real>
__global__ void decideSteadyResidual(AdvanceState* state,const Real* residual,const double* scales,
    SteadyAdvanceControls controls,int components){
    if(threadIdx.x)return;
    bool converged=state->steps-state->initialSteps>=controls.minimumIterations;
    Real maximumRelative=0;
    for(int k=0;k<components;++k){
        const Real value=residual[k],scale=Real(scales[k]);

        Real limit;
        if constexpr(sizeof(Real)==sizeof(float))
            limit=__fadd_rn(Real(controls.absoluteTolerance),__fmul_rn(Real(controls.relativeTolerance),scale));
        else limit=__dadd_rn(Real(controls.absoluteTolerance),__dmul_rn(Real(controls.relativeTolerance),scale));
        converged=converged&&isfinite(value)&&value<=limit;
        if(scale>0)maximumRelative=fmax(maximumRelative,value/scale);
    }
    state->maximumRelative=maximumRelative;state->residualReady=true;
    if(converged)state->stop=AdvanceStop::converged;
}
void appendSteadyCycle(DeviceState* state,ugkp::gpu::AdvanceGraphStorage& owner,
    cudaGraph_t graph,cudaGraphConditionalHandle loop)
{
    using namespace ugkp::gpu::executionGraphDetail;
    if(!owner.pureGas || !state->gasSteadyMode || !owner.steadyConfigured)
        throw std::logic_error("steady gas LTS requires a gas-only state and residual controls");
    const auto controls=owner.steadyControls;
    cudaGraphConditionalHandle run,measure;
    for (auto handle : {&run,&measure})
        checked(cudaGraphConditionalHandleCreate(handle,owner.graph,0,cudaGraphCondAssignDefault));
    const auto prepared=appendRecorded(graph,{},owner.stream,[&]{
        selectPseudoStep<<<1,1,0,owner.stream>>>(state->deviceState,owner.state,
            owner.request,owner.maximumWorkspace+owner.maximumParts);
        if(ugkwpGpuResidentStrictPrepareSteadyStep(state,controls.courant,controls.maximumDt))
            throw std::runtime_error(lastError);
        enterPseudoStep<<<1,1,0,owner.stream>>>(state->deviceState,owner.state,run);
    });
    cudaGraph_t pseudo=nullptr;
    const auto advanced=addIf(graph,run,{prepared},pseudo);
    state->gasGraphMode=0;
    ugkwp::invalidateGasBoundaryLayerPreparation(*state);
    appendRecorded(pseudo,{},owner.stream,[&]{
        const bool mixture=state->gasSpecies.mode!=ugkwp::GasMode::SingleLegacy;
        if(ugkwpGpuResidentStrictAdvanceGasOnly(state,1.0,mixture?0.0:1.0))
            throw std::runtime_error(lastError);
    });
    const auto accepted=appendRecorded(graph,{advanced},owner.stream,[&]{
        acceptSteadyStep<<<1,1,0,owner.stream>>>(state->deviceState,owner.state,
            owner.request,owner.deviceProgress,controls,measure,loop);
    });
    cudaGraph_t checkGraph=nullptr;
    addIf(graph,measure,{accepted},checkGraph);
    appendRecorded(checkGraph,{},owner.stream,[&]{
        const int block=state->fixedCellBlockThreads,grid=(state->nCells+block-1)/block;
        ugkwp::invalidateGasBoundaryLayerPreparation(*state);
        const int faceBlock=state->fixedFaceBlockThreads;
        const int boundaryGrid=(state->nFaces-state->nInternalFaces+faceBlock-1)/faceBlock;
        if(boundaryGrid)updateLegacyGasBoundaryMirrorKernel<<<boundaryGrid,faceBlock,0,owner.stream>>>(state->deviceState,state->gasSteadyBoundaryTime);
        if(advanceGasEulerSubstage(state,0,0,state->gasSteadyBoundaryTime))throw std::runtime_error(lastError);
        steadyGasSpatialResidualKernel<<<grid,block,0,owner.stream>>>(state->deviceState);
        constexpr int components=7+ugkwp::compiledGasSpecies;
        checked(ugkwp::batchedComponentMaximum(state->gasSteadyResidual,state->nCells,components,state->gasSteadyMaximumWorkspace,owner.stream));
        decideSteadyResidual<<<1,1,0,owner.stream>>>(owner.state,
            state->gasSteadyMaximumWorkspace+size_t(ugkwp::componentMaximumParts(state->nCells))*components,
            owner.residualScales,controls,components);
        ugkp::gpu::finishAdvanceSubmissionStep<<<1,1,0,owner.stream>>>(owner.state,owner.request,state->diagnostics,loop);
    });
}
}

extern "C" int ugkwpGpuResidentStrictConfigureSteadyAdvance(void* handle,
    const ugkp::gpu::SteadyAdvanceControls* controls,const double* scales,int components){
    auto* state=asState(handle);
    try{
        using namespace ugkp::gpu;using executionGraphDetail::checked;
        if(!state||!state->advanceGraph||!controls)throw std::logic_error("configure the advance owner before steady controls");
        auto& owner=*state->advanceGraph;
        if(owner.pending)throw std::logic_error("cannot reconfigure active steady advance");
        if(!controls->residualInterval)
            throw std::invalid_argument("steady intervals must be positive");
        owner.clearGraph();owner.steadyControls=*controls;
        if(!scales||components!=7+ugkwp::compiledGasSpecies)throw std::invalid_argument("invalid steady residual normalization");
        if(!owner.residualScales)checked(cudaMalloc(reinterpret_cast<void**>(&owner.residualScales),components*sizeof(double)));
        PinnedTransferQueue::Operation upload(owner.transfers);owner.transfers.upload(owner.residualScales,scales,components*sizeof(double));
        owner.steadyConfigured=true;return 0;
    }catch(const std::exception& error){setLastErrorText(error.what());return 1;}
}
extern "C" int ugkwpGpuResidentStrictCollectSteadyResidual(void* handle,double* residual){
    auto* state=asState(handle);
    try{
        if(!state||!state->advanceGraph||state->advanceGraph->pending)throw std::logic_error("collect advance before its residual report");
        exportSteadyValidationSnapshot(state);
        auto& owner=*state->advanceGraph;constexpr int components=7+ugkwp::compiledGasSpecies;
        ugkp::gpu::PinnedTransferQueue::Operation read(owner.transfers);
        owner.transfers.downloadConverted(residual,state->gasSteadyMaximumWorkspace
            +size_t(ugkwp::componentMaximumParts(state->nCells))*components,components);
        owner.transfers.finish();return 0;
    }catch(const std::exception& error){setLastErrorText(error.what());return 1;}
}

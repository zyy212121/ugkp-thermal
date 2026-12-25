#include "../gpu/MaximumReduction.cuh"
#include "../GpuGasCourant.cuh"

extern "C" int ugkwpGpuResidentStrictComputeGasCourant
(
    void* handle, double dt, double scheduleTime, double* maxCo
)
{
    DeviceState* state=asState(handle);
    if(validateState(state,"compute gas Courant"))return 1;
    if(!maxCo){setLastErrorText("null gas Courant output");return 1;}
    const bool mixture=ugkwp::mixtureGasActive(*state);
    if(!mixture
#ifdef UGKWP_STEADY_APPLICATION
        && !state->gasSteadyBoundaryFrozen
#endif
        && publishStartupWorkPlan(state,dt,scheduleTime))return 1;

    const auto stream=state->gasCaptureStream;
    int status=computeGasCurrentCourantField(state,dt,scheduleTime,state->fixedCellBlockThreads,
        state->fixedFaceBlockThreads,stream);
    GpuReal maximum{};
    if(!status){
        const int block=state->reductionBlockThreads;
        const int parts=std::min(ugkp::gpu::maximumParts(state->nCells,block),state->nFaces);
        auto code=ugkp::gpu::reduceMaximumInto(state->gasFluxPositivityScale,state->nCells,1,
            block,parts,state->gasPhiRhoUx,state->gasPhiRhoE,stream);
        if(code==cudaSuccess)code=cudaMemcpyAsync(&maximum,state->gasPhiRhoE,sizeof(maximum),cudaMemcpyDeviceToHost,stream);
        if(code!=cudaSuccess){setLastError("gas Courant maximum readback",code);status=1;}
    }
    if(status&&!mixture)return 1;
    if(mixture&&!status)status=ResidentCourantTrialPolicy::validate(state);
    const auto error=state->diagnosticOwner?state->diagnosticOwner->observeCompletedWork(stream)
        :cudaStreamSynchronize(stream);
    if(error!=cudaSuccess){setLastError("diagnostics at Courant readback",error);return 1;}
    if(state->diagnosticOwner&&state->diagnosticOwner->dispatchPending())return 1;
    if(status||(mixture&&state->gasModelPoisoned))return 1;
    *maxCo=maximum;
    return 0;
}

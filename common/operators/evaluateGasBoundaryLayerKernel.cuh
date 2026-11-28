#pragma once
#include "../gpu/WorkPlan.H"
#include "gasTransport/GasBoundaryLayerModelState.H"


template<bool Capture=false,class GasState>
__global__ void evaluateGasBoundaryLayerKernel(GasState* state,const unsigned char* active=nullptr)
{
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    if constexpr(ugkwp::GasBoundaryLayerModelCapability<GasState>::value)
    {
        const int worker=blockIdx.x*blockDim.x+threadIdx.x;
        const bool analytic=state->gasBoundaryLayerModel.config.model==ugkwp::gaswall::BoundaryLayerModel::ConstantTransport;
        const int workers=analytic?state->gasBoundaryLayer.count:state->gasBoundaryLayerModel.workspaceCount;
        if(worker>=workers || !ugkwp::gasBoundaryLayerEnabled(*state))return;
        for(int slot=worker;slot<state->gasBoundaryLayer.count;slot+=workers)
            if(!active||active[slot])ugkwp::evaluateGasBoundaryLayerSlot<Capture>(*state,slot,worker);
    }
}

#if defined(__CUDACC__)
#include "gasWall/WallCudaTeam.cuh"

inline __device__ unsigned long long wallLayerDeviceTime()
{
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

inline __device__ void recordWallLayerBlock(ugkwp::WallKernelTiming& timing,unsigned long long started)
{
    const auto ended=wallLayerDeviceTime();
    atomicMax(&timing.invertedStart,~started);
    atomicMax(&timing.end,ended);
    __threadfence();
    if(atomicAdd(&timing.finishedBlocks,1u)==gridDim.x-1u){
        timing.nanoseconds+=timing.end-~timing.invertedStart;
        ++timing.launches;
        timing.finishedBlocks=0;
        timing.invertedStart=0;
        timing.end=0;
    }
}

template<bool Capture=false,int Capacity=0,class GasState>
__global__ void evaluateGasBoundaryLayerTeamKernel
(
    GasState* state,
    const unsigned char* active=nullptr,
    bool measure=false
)
{
    if (!ugkp::diagnostics::blockMayProceed(state->diagnostics)) return;
    if constexpr (ugkwp::GasBoundaryLayerModelCapability<GasState>::value) {
        const bool timed = measure && state->gasBoundaryLayer.kernelTiming;
        const auto started = timed && threadIdx.x == 0 ? wallLayerDeviceTime() : 0;
        const int worker = blockIdx.x;
        const int workers = state->gasBoundaryLayerModel.workspaceCount;
        if (worker < workers && ugkwp::gasBoundaryLayerEnabled(*state)) {
            const ugkwp::gaswall::detail::CudaWallTeam team{};
            for (int slot = worker; slot < state->gasBoundaryLayer.count; slot += workers) {
                if (!active || active[slot]) {
                    ugkwp::evaluateGasBoundaryLayerSlot<Capture,Capacity>(*state, slot, worker, team);
                }
            }
        }
        if (timed) {
            __syncthreads();
            if (threadIdx.x == 0) recordWallLayerBlock(*state->gasBoundaryLayer.kernelTiming, started);
        }
    }
}

template<bool Capture=false,class GasState,class Model>
inline cudaError_t launchGasBoundaryLayerPool(GasState* state,const Model& model,
    int wallCount,cudaStream_t stream,const unsigned char* active=nullptr,bool measure=false)
{
    const bool analytic=model.config.model==ugkwp::gaswall::BoundaryLayerModel::ConstantTransport;
    const int workers=analytic?wallCount:model.workspaceCount;
    if(workers<=0)return cudaErrorInvalidValue;
    if(analytic)
        evaluateGasBoundaryLayerKernel<Capture><<<(workers+ugkp::gpu::workPlan().faceBlockThreads-1)/ugkp::gpu::workPlan().faceBlockThreads,ugkp::gpu::workPlan().faceBlockThreads,0,stream>>>(state,active);
    else
    {
        constexpr int width = ugkwp::gaswall::detail::wallWarpWidth;
#define UGKWP_LAUNCH_WALL_CAPACITY(N) case N: evaluateGasBoundaryLayerTeamKernel<Capture,N><<<workers,width,0,stream>>>(state,active,measure);break
        switch(model.workspaceCapacity)
        {
            UGKWP_LAUNCH_WALL_CAPACITY(24);
            UGKWP_LAUNCH_WALL_CAPACITY(48);
            UGKWP_LAUNCH_WALL_CAPACITY(128);
            default:evaluateGasBoundaryLayerTeamKernel<Capture><<<workers,width,0,stream>>>(state,active,measure);
        }
#undef UGKWP_LAUNCH_WALL_CAPACITY
    }
    return cudaGetLastError();
}

#endif

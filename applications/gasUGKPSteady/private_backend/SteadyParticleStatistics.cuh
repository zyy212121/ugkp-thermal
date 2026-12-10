#pragma once
#include "SteadySamplingMoments.cuh"
#include "../../../common/gasTransport/GasResidentInterval.H"
#include "../../../common/GpuVectorSum.cuh"


struct SteadyParcelInventory {
    DeviceState* state;
    __device__ int count()const {
        return clampRange(*state->particleCountDevice,0,state->particleCapacity);
    }
    __device__ void add(int i,GpuReal* q)const {
        const DeviceState& s=*state;
        if(s.pStatus[i]!=1)return;
        const GpuReal m=s.pm[i],ux=s.pux[i],uy=s.puy[i],uz=s.puz[i];
        q[0]+=m;q[1]+=m*ux;q[2]+=m*uy;q[3]+=m*uz;
        q[4]+=m*(GpuReal(0.5)*(ux*ux+uy*uy+uz*uz)+GpuReal(1.5)*s.pTheta[i]);
        if (s.solveParticleTemperature) q[5]+=materialEnthalpyMoment(m,s.pT[i]);
    }
};
struct SteadyParcelCountBeforeInjection : SteadyParcelInventory {
    __device__ int count()const {
        const int oldCount=SteadyParcelInventory::count();
        if(!threadIdx.x&&!blockIdx.x)state->steadyAuditInjectionBegin=oldCount;
        return oldCount;
    }
};
struct SteadyParcelCountAfterInjection : SteadyParcelInventory {
    __device__ bool blockChanged(int count)const {
        const int first=state->steadyAuditInjectionBegin;
        if(count==first)return false;
        if(count<first)return true;
        // Injection only appends. Other blocks retain the exact previous partial.
        const unsigned firstGroup=unsigned(first)/blockDim.x;
        const unsigned lastGroup=unsigned(count-1)/blockDim.x;
        if(lastGroup-firstGroup>=gridDim.x-1)return true;
        const unsigned firstBlock=firstGroup%gridDim.x;
        const unsigned offset=blockIdx.x>=firstBlock?blockIdx.x-firstBlock:gridDim.x-(firstBlock-blockIdx.x);
        return offset<=lastGroup-firstGroup;
    }
};
struct SteadyGasBoundaryFlux {
    DeviceState* state;double dt;
    __device__ int count()const {return state->nFaces-state->nInternalFaces;}
    __device__ void add(int i,GpuReal* q)const {
        const DeviceState& s=*state;const int f=s.nInternalFaces+i;
        if(coupledFaceNeighbour(s,f)>=0)return;
        const GpuReal intervalDt=GpuReal(ugkwp::gasResidentStepDt(s,dt));
        q[0]-=intervalDt*s.gasPhiRho[f];q[1]-=intervalDt*s.gasPhiRhoUx[f];
        q[2]-=intervalDt*s.gasPhiRhoUy[f];q[3]-=intervalDt*s.gasPhiRhoUz[f];
        q[4]-=intervalDt*s.gasPhiRhoE[f];
        if(ugkwp::mixtureGasActive(s))
            for(int k=0;k<ugkwp::compiledGasSpecies;++k)
                q[5+k]-=intervalDt*s.gasSpecies.flux[k*s.nFaces+f];
    }
};
int configureSteadyAuditStorage(DeviceState* s)
{
    int parcelBlocks=0,gasBlocks=0;
    const int block=ugkp::gpu::workPlan().reductionBlockThreads;
    auto err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&parcelBlocks,
        ugkwp::vectorSumPartials<6,SteadyParcelInventory>,block,6*(block/32)*sizeof(GpuReal));
    if(err==cudaSuccess)err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&gasBlocks,
        ugkwp::vectorSumPartials<GpuSteadySamplingReport::gasFluxFields,SteadyGasBoundaryFlux>,block,GpuSteadySamplingReport::gasFluxFields*(block/32)*sizeof(GpuReal));
    if(err!=cudaSuccess){setLastError("steady audit reduction occupancy",err);return 1;}
    s->steadyAuditParts=s->multiprocessorCount*(parcelBlocks>gasBlocks?parcelBlocks:gasBlocks);


    return allocate(s->steadyAuditWorkspace,
        size_t(6+GpuSteadySamplingReport::gasFluxFields)*s->steadyAuditParts,
        "allocate resident steady audit partials");
}
template<class Inventory,bool ReuseUnchangedBlocks>
int auditSteadyParcelInventory(DeviceState* s,int offset,GpuReal sign)
{
    if(!s->steadyBoundaryBudget||s->particleWorkGrid<=0)return 0;
    const int needed=1+(s->particleCapacity-1)/ugkp::gpu::workPlan().reductionBlockThreads;
    const int parts=needed<s->steadyAuditParts?needed:s->steadyAuditParts;
    const auto err=ugkwp::accumulateVectorSum<6,ReuseUnchangedBlocks>(Inventory{s->deviceState},
        parts,s->steadyAuditWorkspace,s->steadyBoundaryBudget+offset,sign,
        ugkp::gpu::particleRecordingStream(s));
    if(err!=cudaSuccess){setLastError("steady parcel boundary inventory audit",err);return 1;}
    return 0;
}
int auditSteadyGasBoundaryFlux(DeviceState* s,double dt)
{
    if(!s->steadyBoundaryBudget||s->nFaces==s->nInternalFaces)return 0;
    const int needed=1+(s->nFaces-s->nInternalFaces-1)/ugkp::gpu::workPlan().reductionBlockThreads;
    const int parts=needed<s->steadyAuditParts?needed:s->steadyAuditParts;
    const auto err=ugkwp::accumulateVectorSum<GpuSteadySamplingReport::gasFluxFields>(
        SteadyGasBoundaryFlux{s->deviceState,dt},parts,
        s->steadyAuditWorkspace+size_t(6)*s->steadyAuditParts,
        s->steadyBoundaryBudget,GpuReal(1),s->gasCaptureStream);
    if(err!=cudaSuccess){setLastError("steady gas RK boundary flux audit",err);return 1;}
    return 0;
}

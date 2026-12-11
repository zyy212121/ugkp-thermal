#pragma once
#include <cmath>
#include <limits>

namespace {
__global__ void gatherInterfaceExchangeKernel
(
    const GpuWallEnergyState* state,double heatInterval,double radiationInterval,
    const GpuWallEnergy* boundaryRadiation,const ugkp::gpu::ThermalEventState* event
)
{
    const auto& s=*state;
    if(event)
    {
        heatInterval=event->heatInterval;
        radiationInterval=event->radiationDue?event->radiationInterval:0.;
    }
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;
    if(!slot){
        s.interfaceInterval[0]=heatInterval;
        s.interfaceInterval[1]=radiationInterval>heatInterval?radiationInterval-heatInterval:0.;
    }
    if(slot>=s.nEnabledFaces)return;
    const size_t count=s.nEnabledFaces;
    const int face=s.enabledFaceIds[slot];
    const GpuWallEnergy gas=s.gasWallEnergy[face];
    const GpuWallEnergy deposited=s.particleWallHeatTransferEnabled
        ?ugkp::gpu::contactLedgerValue(s.particleWallDepositedEnergy,s.nFaces,face).high:GpuWallEnergy(0);
    const GpuWallEnergy reflected=s.particleWallHeatTransferEnabled
        ?ugkp::gpu::contactLedgerValue(s.particleWallReflectedEnergy,s.nFaces,face).high:GpuWallEnergy(0);
    const auto power=s.interfaceRadiationEnergy[count+slot];
    GpuWallEnergy nextPower=power,energy,gradient;
    if(radiationInterval>0)
    {
        const auto measured=boundaryRadiation?boundaryRadiation[face-s.nInternalFaces]:s.interfaceRadiationEnergy[slot];
        nextPower=measured/GpuWallEnergy(radiationInterval);
        if(heatInterval==radiationInterval)energy=gradient=measured;
        else
        {
            energy=std::fma(-power,GpuWallEnergy(radiationInterval-heatInterval),measured);
            gradient=measured*GpuWallEnergy(heatInterval/radiationInterval);
        }
    }
    else energy=gradient=power*GpuWallEnergy(heatInterval);
    s.interfaceRadiationEnergy[2*count+slot]=nextPower;
    energy=gas+energy;
    gradient=gas+gradient;
    if(s.particleWallHeatTransferEnabled)
    {
        energy+=deposited+reflected;
        gradient+=deposited+reflected;
    }
    s.interfaceCombinedEnergy[slot]=energy;
    s.interfaceCombinedEnergy[count+slot]=gradient;
    const auto denominator=s.interfaceAreas[slot]*GpuWallEnergy(heatInterval);
    s.interfacePreview[slot]=deposited/denominator;
    const auto* output=s.particleContactOutput;
    const auto rebound=output?ugkp::gpu::contactLedgerValue(output,s.nFaces,face).high:reflected;
    const auto lens=output?ugkp::gpu::contactLedgerValue(output+2*size_t(s.nFaces),s.nFaces,face).high:GpuWallEnergy(0);
    s.interfacePreview[count+slot]=rebound/denominator;
    s.interfacePreview[2*count+slot]=lens/denominator;
}

__global__ void gatherBoundaryGasFluxKernel(const GpuWallEnergyState* state)
{
    const auto& s=*state;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=s.nFaces-s.nInternalFaces)return;
    s.boundaryGasFlux[i]=s.gasWallEnergy[s.nInternalFaces+i]
        /(s.boundaryAreas[i]*GpuWallEnergy(s.interfaceInterval[0]));
}

size_t interfacePreviewCount(const GpuWallEnergyState* s)
{
    return 3*size_t(s->nEnabledFaces)+2*size_t(s->nInterfaceSolidFaces);
}

ugkp::gpu::ThermalInterfaceEnergyDeviceView interfaceEnergyView(const GpuWallEnergyState* s)
{
    const auto energy=s->interfacePreview?s->interfacePreview+3*size_t(s->nEnabledFaces):nullptr;
    return {true,s->nInterfaceSolidFaces,energy,nullptr,s->interfaceInterval,
        energy?energy+s->nInterfaceSolidFaces:nullptr,s->interfaceInterval?s->interfaceInterval+1:nullptr};
}

cudaError_t commitInterfaceRadiation(GpuWallEnergyState* s,cudaStream_t stream)
{
    if(!s->nEnabledFaces)return cudaSuccess;
    if(!s->interfaceRadiationEnergy)return cudaErrorInvalidValue;
    const size_t count=s->nEnabledFaces;
    auto* power=s->interfaceRadiationEnergy+count;
    return cudaMemcpyAsync(power,power+count,count*sizeof(*power),cudaMemcpyDeviceToDevice,stream);
}

int prepareInterfaceExchange(GpuWallEnergyState* s,double h,double r,
    const GpuWallEnergy* boundaryRadiation,const ugkp::gpu::ThermalEventState* event,cudaStream_t stream)
{
    if(!s->interfaceInterval)
    {
        setLastErrorText(s,"interface exchange is not configured");
        return 1;
    }
    const int width=ugkp::gpu::workPlan().faceBlockThreads;
    const int count=s->nEnabledFaces;
    const int rows=s->nInterfaceSolidFaces;
    gatherInterfaceExchangeKernel<<<count?(count-1)/width+1:1,width,0,stream>>>(
        s->deviceState,h,r,boundaryRadiation,event);
    auto error=cudaGetLastError();
    const int boundary=s->nFaces-s->nInternalFaces;
    if(error==cudaSuccess&&boundary>0&&s->boundaryGasFlux)
    {
        gatherBoundaryGasFluxKernel<<<(boundary-1)/width+1,width,0,stream>>>(s->deviceState);
        error=cudaGetLastError();
    }
    if(error==cudaSuccess&&rows)
    {
        ugkp::interfaceExchange::sumMappedFaceValues<<<(rows-1)/width+1,width,0,stream>>>(
            rows,s->interfaceRowOffsets,s->interfaceSourceIndices,s->interfaceCombinedEnergy,
            s->interfacePreview+3*size_t(count),count);
        error=cudaGetLastError();
    }
    if(error==cudaSuccess)return 0;
    setLastError(s,"prepare interface exchange",error);
    return 1;
}

bool validInterfaceIntervals(GpuWallEnergyState* s,double h,double r,bool measured)
{
    if(h>0&&std::isfinite(h)&&r>=0&&std::isfinite(r)&&(!r||measured||!s->nEnabledFaces))return true;
    setLastErrorText(s,"invalid interface interval or missing radiation energy");
    return false;
}

bool validInterfaceRadiation(GpuWallEnergyState* s,const ugkp::gpu::RadiationMaterialDeviceView* radiation)
{
    if(!radiation||(radiation->enabled&&radiation->boundaryFaces==s->nFaces-s->nInternalFaces
        &&(!radiation->boundaryFaces||radiation->boundaryEnergy)))return true;
    setLastErrorText(s,"invalid resident interface radiation energy view");
    return false;
}
}

extern "C" int ugkwpGpuResidentStrictConfigureInterfaceExchange
(
    void* handle,int nSolidFaces,const int* rowOffsets,
    const int* sourceIndices,const double* areas,const double* initialRadiationPower
)
{
    auto* s=asState(handle);
    if(validateState(s,"configure interface exchange")!=0)return 1;
    if(nSolidFaces<0||!rowOffsets||s->nEnabledFaces<0||(s->nEnabledFaces&&(!sourceIndices||!areas)))
    {
        setLastErrorText(s,"invalid interface mapping");
        return 1;
    }
    const size_t count=s->nEnabledFaces;
    if(initialRadiationPower)
        for(size_t i=0;i<count;++i)
            if(!std::isfinite(initialRadiationPower[i])
                ||std::fabs(initialRadiationPower[i])>std::numeric_limits<GpuWallEnergy>::max())
            {
                setLastErrorText(s,"invalid initial interface radiation power");
                return 1;
            }
    releaseInterfaceExchange(s);
    s->nInterfaceSolidFaces=nSolidFaces;
    if(allocate(s,s->interfaceRowOffsets,static_cast<size_t>(nSolidFaces)+1,
                "cudaMalloc interface CSR offsets")!=0)return 1;
    if(copyToDevice(s,s->interfaceRowOffsets,rowOffsets,
                static_cast<size_t>(nSolidFaces)+1,"cudaMemcpy interface CSR offsets")!=0)return 1;
    if(count)
    {
        if(allocate(s,s->interfaceSourceIndices,count,"cudaMalloc interface CSR sources")!=0
         ||allocate(s,s->interfaceAreas,count,"cudaMalloc interface areas")!=0
         ||allocate(s,s->interfaceRadiationEnergy,3*count,"cudaMalloc interface radiation")!=0
         ||allocate(s,s->interfaceCombinedEnergy,2*count,"cudaMalloc interface energy")!=0
         ||copyToDevice(s,s->interfaceSourceIndices,sourceIndices,count,
                "cudaMemcpy interface CSR sources")!=0
         ||copyToDevice(s,s->interfaceAreas,areas,count,"cudaMemcpy interface areas")!=0)
            return 1;
    }
    if(count&&s->particleWallHeatTransferEnabled&&allocate(s,s->particleContactOutput,
        4*size_t(s->nFaces),"cudaMalloc contact output ledgers"))return 1;
    const size_t previewCount=interfacePreviewCount(s);
    if(previewCount&&allocate(s,s->interfacePreview,previewCount,"cudaMalloc interface preview")!=0)return 1;
    if(allocate(s,s->interfaceInterval,2,"cudaMalloc interface interval")!=0)return 1;
    cudaError_t error=cudaMemset(s->interfaceInterval,0,2*sizeof(double));
    if(error==cudaSuccess)error=clearContactOutput(s,s->nFaces,nullptr);
    if(error==cudaSuccess&&previewCount)error=cudaMemset(s->interfacePreview,0,previewCount*sizeof(*s->interfacePreview));
    if(error==cudaSuccess&&count)
        error=cudaMemset(s->interfaceRadiationEnergy,0,3*count*sizeof(*s->interfaceRadiationEnergy));
    if(error==cudaSuccess&&count&&initialRadiationPower)
    {
        auto* power=s->interfaceRadiationEnergy+count;
        if(copyToDevice(s,power,initialRadiationPower,count,"cudaMemcpy initial interface radiation power"))return 1;
        error=cudaMemcpy(power+count,power,count*sizeof(*power),cudaMemcpyDeviceToDevice);
    }
    if(error!=cudaSuccess){setLastError(s,"initialize interface exchange workspace",error);return 1;}
    return syncGasWallLedgerPointers(s,"cudaMemcpy interface exchange pointers");
}

extern "C" int ugkwpGpuResidentStrictPreviewInterfaceExchange
(
    void* handle,double deltaT,const double* radiationEnergy,double* preview,double radiationInterval
)
{
    auto* s=asState(handle);
    if(validateState(s,"preview interface exchange")
        ||!validInterfaceIntervals(s,deltaT,radiationInterval,radiationEnergy!=nullptr))return 1;
    if(radiationInterval>0&&copyToDevice(s,s->interfaceRadiationEnergy,
        radiationEnergy,static_cast<size_t>(s->nEnabledFaces),"cudaMemcpy compact interface radiation energy"))return 1;
    if(prepareInterfaceExchange(s,deltaT,radiationInterval,nullptr,nullptr,nullptr))return 1;
    return preview?copyToHost(s,preview,s->interfacePreview,interfacePreviewCount(s),
        "cudaMemcpy compact interface exchange preview"):0;
}

extern "C" int ugkwpGpuResidentStrictCommitInterfaceRadiation(void* handle)
{
    auto* s=asState(handle);
    if(validateState(s,"commit interface radiation"))return 1;
    const auto error=commitInterfaceRadiation(s,nullptr);
    if(error==cudaSuccess)return 0;
    setLastError(s,"commit interface radiation",error);
    return 1;
}

extern "C" int ugkwpGpuResidentStrictBorrowInterfaceExchange(void* handle,ugkp::gpu::ThermalInterfaceEnergyDeviceView* output){
    auto* s=asState(handle);if(!output||validateState(s,"borrow interface exchange")!=0)return 1;
    *output=interfaceEnergyView(s);
    return 0;
}
extern "C" int ugkwpGpuResidentStrictCollectInterfaceExchange(void* handle,double* output){
    auto* s=asState(handle);if(validateState(s,"publish interface exchange")!=0)return 1;
    return copyToHost(s,output,s->interfacePreview,3*size_t(s->nEnabledFaces),"publish interface exchange");
}
extern "C" int ugkwpGpuResidentStrictCollectBoundaryGasFlux(void* handle,double* output){
    auto* s=asState(handle);if(!output||validateState(s,"publish boundary gas flux")!=0)return 1;
    if(!s->boundaryGasFlux){setLastErrorText(s,"boundary gas flux is not configured");return 1;}
    return copyToHost(s,output,s->boundaryGasFlux,size_t(s->nFaces-s->nInternalFaces),"publish boundary gas flux");
}

extern "C" int ugkwpGpuResidentStrictPreviewInterfaceExchangeDevice
(
    void* handle,double deltaT,
    const ugkp::gpu::RadiationMaterialDeviceView* radiation,double* preview,
    ugkp::gpu::ThermalInterfaceEnergyDeviceView* solidEnergy,double radiationInterval
)
{
    if(solidEnergy)*solidEnergy={};
    auto* s=asState(handle);
    if(validateState(s,"preview resident interface exchange")
        ||!validInterfaceIntervals(s,deltaT,radiationInterval,radiation!=nullptr)
        ||!validInterfaceRadiation(s,radiation))return 1;
    if(radiation){
        cudaError_t error=cudaSuccess;
        if(!s->interfaceInputReady)error=cudaEventCreateWithFlags(&s->interfaceInputReady,cudaEventDisableTiming);
        if(error==cudaSuccess)error=cudaEventRecord(s->interfaceInputReady,static_cast<cudaStream_t>(radiation->producerStream));
        if(error==cudaSuccess)error=cudaStreamWaitEvent(nullptr,s->interfaceInputReady,0);
        if(error!=cudaSuccess){setLastError(s,"wait for resident interface radiation",error);return 1;}
    }
    if(prepareInterfaceExchange(s,deltaT,radiationInterval,radiation?radiation->boundaryEnergy:nullptr,
        nullptr,nullptr))return 1;
    if(radiation){
        cudaError_t error=cudaEventRecord(s->interfaceInputReady,nullptr);
        if(error==cudaSuccess)error=cudaStreamWaitEvent(static_cast<cudaStream_t>(radiation->producerStream),s->interfaceInputReady,0);
        if(error!=cudaSuccess){setLastError(s,"return resident interface radiation",error);return 1;}
    }
    if(preview&&copyToHost(s,preview,s->interfacePreview,interfacePreviewCount(s),"publish interface exchange preview"))return 1;
    if(solidEnergy)*solidEnergy=interfaceEnergyView(s);
    return 0;
}

namespace ugkp { namespace thermal {
int enqueueThermalInterface(void* handle,const gpu::ThermalEventState* event,
    const gpu::RadiationMaterialDeviceView* radiation,void* executionStream){
    auto* s=asState(handle);
    if(validateState(s,"parent thermal interface")||!event||!validInterfaceRadiation(s,radiation))return 1;
    return prepareInterfaceExchange(s,0,0,radiation?radiation->boundaryEnergy:nullptr,event,
        static_cast<cudaStream_t>(executionStream));
}
int enqueueThermalLedgerReset(void* handle,void* executionStream){
    auto* s=asState(handle);const auto stream=static_cast<cudaStream_t>(executionStream);
    if(validateState(s,"parent thermal ledger commit"))return 1;
    if(!s->gasWallEnergy){setLastErrorText(s,"parent gas wall ledger is unavailable");return 1;}
    cudaError_t error=cudaMemsetAsync(s->gasWallEnergy,0,s->nFaces*sizeof(*s->gasWallEnergy),stream);
    if(error==cudaSuccess&&s->particleWallHeatTransferEnabled){
        if(!s->particleWallDepositedEnergy||!s->particleWallReflectedEnergy){
            setLastErrorText(s,"parent particle wall ledgers are unavailable");return 1;
        }
        error=clearParticleLedger(s->particleWallDepositedEnergy,s->nFaces,s->nFaces,stream);
        if(error==cudaSuccess)error=clearParticleLedger(s->particleWallReflectedEnergy,s->nFaces,s->nFaces,stream);
        if(error==cudaSuccess)error=clearContactOutput(s,s->nFaces,stream);
    }
    if(error==cudaSuccess)error=commitInterfaceRadiation(s,stream);
    if(error!=cudaSuccess){setLastError(s,"commit parent thermal ledgers",error);return 1;}return 0;
}
}}

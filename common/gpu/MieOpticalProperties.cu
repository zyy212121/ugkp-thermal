#include "WorkPlan.H"
#include "MieOpticalProperties.H"
#include "PinnedTransferQueue.cuh"
#include "MiePhaseBalance.cuh"
#include <stdexcept>
#include <string>
namespace ugkp { namespace gpu { namespace {
void checked(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(std::string("CUDA Mie optics: ")+cudaGetErrorString(code));}
template<class T> struct Array {
    T* ptr=nullptr;std::size_t capacity=0;
    ~Array(){if(ptr)cudaFree(ptr);}
    void reserve(std::size_t n){if(n<=capacity)return;T* next=nullptr;checked(cudaMalloc(reinterpret_cast<void**>(&next),n*sizeof(T)));if(ptr)cudaFree(ptr);ptr=next;capacity=n;}
    void upload(const std::vector<T>& input,PinnedTransferQueue& queue){reserve(input.size());queue.upload(ptr,input.data(),input.size()*sizeof(T));}
};
__global__ void evaluateOptics(int count,MieOpticalTableView table,const MieOpticalQuery* input,MieOpticalResult* output){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)output[i]=mieOpticalProperties(table,input[i]);
}

}
struct MieOpticalProperties::Implementation {
    cudaStream_t stream=nullptr;PinnedTransferQueue transfers;
    Array<RadiationReal> temperature,diameter,mu,band,absorption,scattering,extinction,phase;
    Array<RadiationReal> weights,cosines,singleScaling,nextSingleScaling,rowError,columnError;
    Array<MiePhaseScale> scaling,nextScaling;
    Array<MieBracket> phaseBrackets;Array<MiePhaseMetrics> phaseMetrics;
    Array<MieOpticalQuery> queries;Array<MieOpticalResult> results;MieOpticalTableView table;
    template<class Scale> void balance(const std::vector<MieOpticalQuery>&,const std::vector<RadiationReal>&,
        const std::vector<RadiationReal>&,RadiationReal,int,std::vector<Scale>&,std::vector<MiePhaseMetrics>&,
        Array<Scale>&,Array<Scale>&);
    Implementation(){checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));transfers.bind(stream);}
    ~Implementation(){transfers.discard();if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
};
MieOpticalProperties::MieOpticalProperties(const MieOpticalTable& table):data_(new Implementation){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfers);
    d.temperature.upload(table.temperature,d.transfers);d.diameter.upload(table.diameter,d.transfers);
    d.mu.upload(table.mu,d.transfers);d.band.upload(table.band,d.transfers);
    d.absorption.upload(table.absorption,d.transfers);d.scattering.upload(table.scattering,d.transfers);
    d.extinction.upload(table.extinction,d.transfers);d.phase.upload(table.phase,d.transfers);
    d.table={int(table.temperature.size()),int(table.diameter.size()),int(table.mu.size()),d.temperature.ptr,d.diameter.ptr,
        d.mu.ptr,d.band.ptr,d.absorption.ptr,d.scattering.ptr,d.extinction.ptr,d.phase.ptr};d.transfers.finish();
}
MieOpticalProperties::~MieOpticalProperties()=default;
MieOpticalTableView MieOpticalProperties::deviceTable()const noexcept{return data_->table;}
template<class Scale>
void MieOpticalProperties::Implementation::balance(const std::vector<MieOpticalQuery>& input,const std::vector<RadiationReal>& ordinates,
    const std::vector<RadiationReal>& directionCosines,RadiationReal tolerance,int maximumIterations,std::vector<Scale>& published,
    std::vector<MiePhaseMetrics>& metrics,Array<Scale>& current,Array<Scale>& next){
    PinnedTransferQueue::Operation operation(transfers);
    const int directions=ordinates.size();
    const std::size_t entries=input.size()*ordinates.size();
    queries.upload(input,transfers);weights.upload(ordinates,transfers);cosines.upload(directionCosines,transfers);
    phaseBrackets.reserve(directionCosines.size());current.reserve(entries);next.reserve(entries);
    rowError.reserve(entries);columnError.reserve(entries);phaseMetrics.reserve(input.size());
    const int threads=workPlan().radiationBlockThreads;
    if(!directionCosines.empty())mieDetail::phaseBrackets<<<(directionCosines.size()+threads-1)/threads,threads,0,stream>>>(
        directionCosines.size(),table,cosines.ptr,phaseBrackets.ptr);
    published.resize(entries);metrics.resize(input.size());
    if(!input.empty()){
        mieDetail::balancePhase<<<input.size(),threads,0,stream>>>(input.size(),directions,table,queries.ptr,weights.ptr,
            phaseBrackets.ptr,tolerance,maximumIterations,current.ptr,next.ptr,rowError.ptr,columnError.ptr,phaseMetrics.ptr);
        transfers.download(published.data(),current.ptr,entries*sizeof(Scale));
        transfers.download(metrics.data(),phaseMetrics.ptr,metrics.size()*sizeof(MiePhaseMetrics));
    }
    transfers.finish();
}
void MieOpticalProperties::balance(const std::vector<MieOpticalQuery>& input,const std::vector<RadiationReal>& weights,
    const std::vector<RadiationReal>& cosines,RadiationReal tolerance,int maximumIterations,std::vector<RadiationReal>& scaling,
    std::vector<MiePhaseMetrics>& metrics){
    data_->balance(input,weights,cosines,tolerance,maximumIterations,scaling,metrics,data_->singleScaling,data_->nextSingleScaling);
}
void MieOpticalProperties::balance(const std::vector<MieOpticalQuery>& input,const std::vector<RadiationReal>& weights,
    const std::vector<RadiationReal>& cosines,RadiationReal tolerance,int maximumIterations,std::vector<MiePhaseScale>& scaling,
    std::vector<MiePhaseMetrics>& metrics){
    data_->balance(input,weights,cosines,tolerance,maximumIterations,scaling,metrics,data_->scaling,data_->nextScaling);
}
void MieOpticalProperties::evaluate(const std::vector<MieOpticalQuery>& input,std::vector<MieOpticalResult>& output){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfers);d.queries.upload(input,d.transfers);d.results.reserve(input.size());output.resize(input.size());
    if(!input.empty()){evaluateOptics<<<(input.size()+ugkp::gpu::workPlan().radiationBlockThreads-1)/ugkp::gpu::workPlan().radiationBlockThreads,ugkp::gpu::workPlan().radiationBlockThreads,0,d.stream>>>(input.size(),d.table,d.queries.ptr,d.results.ptr);
        d.transfers.download(output.data(),d.results.ptr,output.size()*sizeof(MieOpticalResult));}
    d.transfers.finish();
}
}}

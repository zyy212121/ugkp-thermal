// Included after the definition of ImplicitDiffusion::Implementation.
namespace {
__device__ inline double radiationHistoryNorm(double local,double* partial){
    partial[threadIdx.x]=local;
    __syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2){
        if(threadIdx.x<stride)partial[threadIdx.x]+=partial[threadIdx.x+stride];
        __syncthreads();
    }
    const double sum=partial[0];
    __syncthreads();
    return sum;
}

__global__ void diffuseRadiationHistory(int cells,int internal,const int* offsets,const int* faces,
    const int* owner,const int* neighbour,const int* selected,const GpuReal* supplied,const GpuReal* gradient,
    const GpuReal* volume,const GpuReal* capacity,const GpuReal* gamma,const GpuReal* area,const GpuReal* delta,
    const double* span,const int* iteration,double* history,diagnostics::DeviceContext* context){
    if(*iteration!=1||!(*span>0))return;
    __shared__ double partial[256];
    auto* pending=history+cells;
    auto* next=pending+cells;
    auto* inverse=next+cells;
    auto* conductance=inverse+cells;
    const double age=*span*0.5;
    for(int f=threadIdx.x;f<internal;f+=blockDim.x)
        conductance[f]=age*double(gamma[f])*area[f]*delta[f];
    __syncthreads();
    double norm=0;
    for(int c=threadIdx.x;c<cells;c+=blockDim.x){
        double input=0,diagonal=double(volume[c])*capacity[c];
        for(int j=offsets[c];j<offsets[c+1];++j){
            const int f=faces[j];
            if(f<internal)diagonal+=conductance[f];
            else if(selected[f-internal])input+=double(supplied[f-internal])-gradient[f-internal];
        }
        history[c]=0;
        inverse[c]=1./diagonal;
        pending[c]=input;
        norm+=fabs(input);
    }
    const double initial=radiationHistoryNorm(norm,partial);
    if(initial==0)return;
    for(int step=0;step<2048;++step){
        double remaining=0;
        for(int c=threadIdx.x;c<cells;c+=blockDim.x){
            history[c]+=0.75*double(volume[c])*capacity[c]*inverse[c]*pending[c];
            double incoming=0;
            for(int j=offsets[c];j<offsets[c+1];++j){
                const int f=faces[j];if(f>=internal)continue;
                const int other=owner[f]==c?neighbour[f]:owner[f];
                incoming+=conductance[f]*inverse[other]*pending[other];
            }
            incoming=0.75*incoming+0.25*pending[c];
            next[c]=incoming;
            remaining+=fabs(incoming);
        }
        __syncthreads();
        auto* swap=next;next=pending;pending=swap;
        if((step&15)==15){
            const double remainder=radiationHistoryNorm(remaining,partial);
            if(remainder<=initial*1e-10)break;
            if(step==2047&&!threadIdx.x&&context){
                using namespace diagnostics;
                recordWarning(context,makeRecord(Code::AccuracyResidual,34006,0,step+1,
                    EntityKind::None,-1,-1,remainder/initial,1e-10,0,Quantity::Accuracy));
            }
        }
    }
    for(int c=threadIdx.x;c<cells;c+=blockDim.x)history[c]+=pending[c];
}

__global__ void solidIncrementRhs(int n,int internal,const int* offsets,const int* faces,const int* signs,
    const GpuReal* flux,const int* prescribed,const GpuReal* supplied,const GpuReal* volume,
    const GpuReal* storage,const GpuReal* interval,CompensatedField<GpuReal> correction,GpuReal* rhs,
    const double* span,const GpuReal* gradient,const double* history){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;
    const GpuReal dt=*interval;
    const bool distributed=span&&*span>0;
    const auto* boundary=distributed?gradient:supplied;
    GpuReal received=thermal::energyBalance::cellInwardHeat(offsets[c],offsets[c+1],faces,signs,flux,dt,
        [&](int f,GpuReal heat){return f>=internal&&prescribed&&prescribed[f-internal]?boundary[f-internal]:heat;});
    if(distributed)received=GpuReal(double(received)+history[c]);
    const GpuReal defect=thermal::energyBalance::residual(volume[c]*storage[c],GpuReal(0),received);
    correction.set(c,{});rhs[c]=-defect/dt;
}
}
void ImplicitDiffusion::prepareTemperatureIncrement(){
    auto& d=*data_;d.faceFlux.reserve(d.owner.size());
    if(d.interfaceEnergy[0].predictionSpan)
        d.radiationHistory.reserve(4*std::size_t(d.cells)+d.internal);
    if(d.temperatureRemainder.capacity<std::size_t(d.cells)){
        if(d.hostAnchor.size()==std::size_t(d.cells))d.setHostRemainder(d.hostAnchor.data(),d.cells);
        else{d.temperatureRemainder.reserve(d.cells);checked(cudaMemsetAsync(d.temperatureRemainder.ptr,0,d.cells*sizeof(GpuReal),d.stream));}
    }
}
void ImplicitDiffusion::enqueueTemperatureIncrementAssembly(void* stream,const double* interval,const GpuReal* anchors,
    CompensatedField<GpuReal> offsets,const GpuReal* storage,CompensatedField<GpuReal> correction,GpuReal* rhs,const int* iteration,diagnostics::DeviceContext* context){
    auto& d=*data_;const auto target=static_cast<cudaStream_t>(stream);
    d.assemblePrepared(target,interval,offsets.high,0,anchors,offsets.low);
    d.enqueueFlux(target,false,offsets.high,0,anchors,offsets.low);
    const int threads=workPlan().thermalBlockThreads;
    const auto* span=d.interfaceEnergy[0].predictionSpan;
    if(span&&d.cells)diffuseRadiationHistory<<<1,256,0,target>>>(d.cells,d.internal,d.offsets.ptr,d.faces.ptr,
        d.deviceOwner.ptr,d.deviceNeighbour.ptr,d.prescribedSelected.ptr,d.prescribedEnergy.ptr,d.gradientEnergy.ptr,
        d.volume.ptr,d.prepared.capacity,d.gamma.ptr,d.area.ptr,d.delta.ptr,span,iteration,d.radiationHistory.ptr,context);
    if(d.cells)solidIncrementRhs<<<(d.cells+threads-1)/threads,threads,0,target>>>(d.cells,d.internal,d.offsets.ptr,
        d.faces.ptr,d.signs.ptr,d.faceFlux.ptr,d.prescribedSelected.ptr,d.prescribedEnergy.ptr,d.volume.ptr,
        storage,d.operatorInterval.ptr,correction,rhs,span,d.gradientEnergy.ptr,d.radiationHistory.ptr);
}
void ImplicitDiffusion::enqueueIncrementBoundaryFlux(void* stream,const GpuReal* anchors,CompensatedField<GpuReal> offsets){
    data_->enqueueFlux(static_cast<cudaStream_t>(stream),true,offsets.high,0,anchors,offsets.low);
}
const GpuReal* ImplicitDiffusion::deviceAppliedConductivity()const{return data_->appliedConductivity.ptr;}
GpuReal* ImplicitDiffusion::deviceTemperatureRemainder()const{return data_->temperatureRemainder.ptr;}

void ImplicitDiffusion::prepareFixedGradientBoundary(const std::vector<int>& selected,const std::vector<double>& initial){
    if(selected.size()!=initial.size())throw std::invalid_argument("fixed-gradient boundary extent mismatch");
    auto& d=*data_;
    if(d.cachedPrescribedSelected!=selected){
        d.prescribedSelected.upload(selected,d.transfers);d.cachedPrescribedSelected=selected;
    }
    std::vector<FixedGradientFace> state(initial.size());
    for(std::size_t i=0;i<initial.size();++i){
        state[i].temperature=FixedGradientFace::fromHost(initial[i]);
        state[i].previousTemperature=state[i].temperature;
    }
    d.wallState.reserve(state.size());d.wallCount=static_cast<int>(state.size());
    uploadFixedGradientBoundary(state);
}
FixedGradientBoundary ImplicitDiffusion::fixedGradientBoundary()const{return data_->wall();}

void ImplicitDiffusion::uploadFixedGradientBoundary(const std::vector<FixedGradientFace>& state){
    auto& d=*data_;
    if(state.size()!=std::size_t(d.wallCount))throw std::invalid_argument("fixed-gradient state extent mismatch");
    d.transfers.upload(d.wallState.ptr,state.data(),state.size()*sizeof(FixedGradientFace));
}
std::vector<FixedGradientFace> ImplicitDiffusion::downloadFixedGradientBoundary()const{
    auto& d=*data_;std::vector<FixedGradientFace> state(d.wallCount);
    d.transfers.download(state.data(),d.wallState.ptr,state.size()*sizeof(FixedGradientFace));
    d.transfers.finish();return state;
}

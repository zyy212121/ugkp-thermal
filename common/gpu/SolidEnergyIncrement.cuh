// Included after the definition of ImplicitDiffusion::Implementation.
namespace {
__global__ void solidIncrementRhs(int n,int internal,const int* offsets,const int* faces,const int* signs,
    const GpuReal* flux,const int* prescribed,const GpuReal* supplied,const GpuReal* volume,
    const GpuReal* storage,const GpuReal* interval,GpuReal* correction,GpuReal* rhs){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;
    const GpuReal dt=*interval;
    const GpuReal received=thermal::energyBalance::cellInwardHeat(offsets[c],offsets[c+1],faces,signs,flux,dt,
        [&](int f,GpuReal heat){return f>=internal&&prescribed&&prescribed[f-internal]?supplied[f-internal]:heat;});
    const GpuReal defect=thermal::energyBalance::residual(volume[c]*storage[c],GpuReal(0),received);
    correction[c]=0;rhs[c]=-defect/dt;
}
}
void ImplicitDiffusion::prepareTemperatureIncrement(){
    auto& d=*data_;d.faceFlux.reserve(d.owner.size());
    if(d.temperatureRemainder.capacity<std::size_t(d.cells)){
        if(d.hostAnchor.size()==std::size_t(d.cells))d.setHostRemainder(d.hostAnchor.data(),d.cells);
        else{d.temperatureRemainder.reserve(d.cells);checked(cudaMemsetAsync(d.temperatureRemainder.ptr,0,d.cells*sizeof(GpuReal),d.stream));}
    }
}
void ImplicitDiffusion::enqueueTemperatureIncrementAssembly(void* stream,const double* interval,const GpuReal* anchors,
    const GpuReal* offsets,const GpuReal* storage,GpuReal* correction,GpuReal* rhs){
    auto& d=*data_;const auto target=static_cast<cudaStream_t>(stream);
    d.assemblePrepared(target,interval,offsets,0,anchors);
    d.enqueueFlux(target,false,offsets,0,anchors);
    const int threads=workPlan().thermalBlockThreads;
    if(d.cells)solidIncrementRhs<<<(d.cells+threads-1)/threads,threads,0,target>>>(d.cells,d.internal,d.offsets.ptr,
        d.faces.ptr,d.signs.ptr,d.faceFlux.ptr,d.prescribedSelected.ptr,d.prescribedEnergy.ptr,d.volume.ptr,
        storage,d.operatorInterval.ptr,correction,rhs);
}
void ImplicitDiffusion::enqueueIncrementBoundaryFlux(void* stream,const GpuReal* anchors,const GpuReal* offsets){
    data_->enqueueFlux(static_cast<cudaStream_t>(stream),true,offsets,0,anchors);
}
const GpuReal* ImplicitDiffusion::deviceAppliedConductivity()const{return data_->appliedConductivity.ptr;}
GpuReal* ImplicitDiffusion::deviceTemperatureRemainder()const{return data_->temperatureRemainder.ptr;}

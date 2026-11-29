// Included inside ugkp::gpu after the property storage and Aitken reduction.
namespace {
__global__ void applyTemperatureIncrement(int n,const GpuReal* anchors,GpuReal* offsets,GpuReal* previous,
    const GpuReal* correction,const GpuReal* relaxation,GpuReal* temperature,GpuReal* remainder,GpuReal* history){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    previous[i]=offsets[i];
    const GpuReal weight=relaxation?*relaxation:GpuReal(1);
    offsets[i]=std::fma(weight,correction[i],previous[i]);
    // TwoSum retains the low part of the published absolute temperature.
    const GpuReal sum=anchors[i]+offsets[i],portion=sum-anchors[i];
    remainder[i]=(anchors[i]-(sum-portion))+(offsets[i]-portion);
    temperature[i]=sum;
    if(history)history[i]=correction[i];
}
}
void SolidThermalProperties::enqueueTemperatureIncrement(GpuReal* offsets,GpuReal* previous,const GpuReal* correction,
    GpuReal* temperature,GpuReal* remainder,int count,SolidThermalIteration* iteration,const SolidThermalIterationControls& controls,void* executionStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(executionStream);
    const int threads=workPlan().thermalBlockThreads;
    if(controls.aitken){
        aitkenRelaxation<<<1,threads,2*threads*sizeof(GpuReal),stream>>>(count,correction,d.residualHistory.ptr,false,
            controls.initialRelaxation,controls.minimumRelaxation,controls.maximumRelaxation,controls.small,d.relaxation.ptr,iteration);
        checked(cudaMemcpyAsync(&iteration->relaxation,d.relaxation.ptr,sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
    }
    if(count)applyTemperatureIncrement<<<(count+threads-1)/threads,threads,0,stream>>>(count,d.cellAnchors.ptr,offsets,
        previous,correction,controls.aitken?d.relaxation.ptr:nullptr,temperature,remainder,controls.aitken?d.residualHistory.ptr:nullptr);
}

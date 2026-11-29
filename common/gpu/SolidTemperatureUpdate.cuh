// Included inside ugkp::gpu after the property storage and Aitken reduction.
namespace {
__global__ void applyTemperatureIncrement(int n,const GpuReal* anchors,CompensatedField<GpuReal> offsets,
    CompensatedField<GpuReal> previous,CompensatedField<GpuReal> correction,const GpuReal* relaxation,
    GpuReal* temperature,GpuReal* remainder,CompensatedField<GpuReal> history){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    auto offset=offsets.get(i);
    previous.set(i,offset);
    const auto step=correction.get(i);
    offset.addProduct(relaxation?*relaxation:GpuReal(1),step);
    offsets.set(i,offset);
    const auto absolute=offset.shifted(anchors[i]);
    temperature[i]=absolute.high;remainder[i]=absolute.low;
    if(history.high)history.set(i,step);
}
}
void SolidThermalProperties::enqueueTemperatureIncrement(CompensatedField<GpuReal> offsets,CompensatedField<GpuReal> previous,
    CompensatedField<GpuReal> correction,GpuReal* temperature,GpuReal* remainder,int count,
    SolidThermalIteration* iteration,const SolidThermalIterationControls& controls,void* executionStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(executionStream);
    const int threads=workPlan().thermalBlockThreads;
    if(controls.aitken){
        aitkenRelaxation<<<1,threads,2*threads*sizeof(GpuReal),stream>>>(count,correction.high,d.residualHistory.ptr,false,
            controls.initialRelaxation,controls.minimumRelaxation,controls.maximumRelaxation,controls.small,d.relaxation.ptr,iteration,correction.low,d.residualHistoryLow.ptr);
        checked(cudaMemcpyAsync(&iteration->relaxation,d.relaxation.ptr,sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
    }
    if(count)applyTemperatureIncrement<<<(count+threads-1)/threads,threads,0,stream>>>(count,d.cellAnchors.ptr,offsets,
        previous,correction,controls.aitken?d.relaxation.ptr:nullptr,temperature,remainder,{controls.aitken?d.residualHistory.ptr:nullptr,d.residualHistoryLow.ptr});
}

// The checkpoint API uses extensive joules in double. Each build keeps its own
// scalar type on the device, including the tail of the accumulated face heat.
int downloadParticleLedger(GpuWallEnergyState* s,double* output,const GpuWallEnergy* field,
    size_t count,const char* name){
    if(!count)return 0;
    std::vector<GpuWallEnergy> tail(count);
    if(copyToHost(s,output,field,count,name) ||
       copyToHost(s,tail.data(),field+s->nFaces,count,name))return 1;
    for(size_t i=0;i<count;++i)output[i]+=static_cast<double>(tail[i]);
    return 0;
}
int uploadParticleLedger(GpuWallEnergyState* s,GpuWallEnergy* field,const double* input,
    size_t count,const char* name){
    if(!count)return 0;
    std::vector<GpuWallEnergy> tail(count);
    for(size_t i=0;i<count;++i)
        tail[i]=static_cast<GpuWallEnergy>(input[i]-static_cast<double>(static_cast<GpuWallEnergy>(input[i])));
    return copyToDevice(s,field,input,count,name) ||
        copyToDevice(s,field+s->nFaces,tail.data(),count,name);
}
cudaError_t clearParticleLedger(GpuWallEnergy* field,size_t stride,size_t count,cudaStream_t stream){
    if(count==stride)return cudaMemsetAsync(field,0,2*count*sizeof(*field),stream);
    auto error=cudaMemsetAsync(field,0,count*sizeof(*field),stream);
    if(error==cudaSuccess)error=cudaMemsetAsync(field+stride,0,count*sizeof(*field),stream);
    return error;
}

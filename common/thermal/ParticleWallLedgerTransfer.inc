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

cudaError_t clearContactOutput(GpuWallEnergyState* s,size_t count,cudaStream_t stream){
    if(!s->particleContactOutput||!count)return cudaSuccess;
    const size_t stride=s->nFaces;
    if(count==stride)return cudaMemsetAsync(s->particleContactOutput,0,4*stride*sizeof(GpuWallEnergy),stream);
    auto err=clearParticleLedger(s->particleContactOutput,stride,count,stream);
    if(err==cudaSuccess)err=clearParticleLedger(s->particleContactOutput+2*stride,stride,count,stream);
    return err;
}

int peekContactOutput(GpuWallEnergyState* s,int first,size_t count,double* rebound,double* lens){
    if(!s->particleContactOutput){
        std::fill_n(rebound,count,0.);
        std::fill_n(lens,count,0.);
        return 0;
    }
    const auto* p=s->particleContactOutput+first;
    return downloadParticleLedger(s,rebound,p,count,"read rebound output")
        || downloadParticleLedger(s,lens,p+2*size_t(s->nFaces),count,"read lens output");
}

int restoreContactOutput(GpuWallEnergyState* s,int first,size_t count,const double* rebound,const double* lens){
    if(!s->particleContactOutput)return 0;
    auto* p=s->particleContactOutput+first;
    return uploadParticleLedger(s,p,rebound,count,"restore rebound output")
        || uploadParticleLedger(s,p+2*size_t(s->nFaces),lens,count,"restore lens output");
}

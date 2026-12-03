#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include "PackingReception.H"
char lastError[256]{};
void setLastError(const char* name,cudaError_t e){std::snprintf(lastError,sizeof(lastError),"%s: %s",name,cudaGetErrorString(e));std::fprintf(stderr,"%s\n",lastError);}
#include "gpu/ResidentStorage.cuh"
#include "GpuParticleInteriorBounds.cuh"
struct Owner { ugkp::PackingReception reception; int nCells=1,particleCapacity=1;Owner* deviceState=nullptr; };
int main(){
    using Box=ugkp::particleTracking::InteriorBounds;
    int begin=0,count=6;double x=0,y=0,z=0,len=1;
    const double nx[]={1,-1,0,0,0,0,1,-1,0,0,0,0},ny[]={0,0,1,-1,0,0,0,0,1,-1,0,0},nz[]={0,0,0,0,1,-1,0,0,0,0,1,-1};
    const double d[]={1,1,1,1,1,1,3,-1,1,1,1,1};
    UploadedDonorGeometry g{&begin,&count,&x,&y,&z,&len,nx,ny,nz,d};Owner s{},readback{};
    if(allocate(s.deviceState,1,"owner") || copyToDevice(s.deviceState,&s,1,"initial state"))return 2;
    if(publishUploadedDonorBounds(&s,g) || s.reception.donorStorage)return 3;
    if(allocate(s.reception.mass,1,"mass"))return 2;
    auto visible=[&](bool enabled){return !copyToHost(&readback,s.deviceState,1,"read view") && bool(readback.reception.donorBounds)==enabled;};
    if(publishUploadedDonorBounds(&s,g)||!visible(true))return 4;
    Box box{};auto* storage=s.reception.donorStorage;
    if(copyToHost(&box,readback.reception.donorBounds,1,"read bounds")||!box.contains(0.,0.,0.))return 5;
    cudaStream_t stream;cudaGraph_t deferred;
    if(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)!=cudaSuccess || cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess)return 9;
    if(cudaMemsetAsync(&s.deviceState->reception.donorBounds,0,sizeof(Box*),stream)!=cudaSuccess || cudaStreamEndCapture(stream,&deferred)!=cudaSuccess)return 9;
    s.reception.donorBounds=nullptr;
    if(!visible(true))return 9;
    if(setUploadedDonorBounds(&s,nullptr)||!visible(false)){std::fprintf(stderr,"完整重传前仍可见已失效内盒\n");return 6;}
    cudaGraphDestroy(deferred);cudaStreamDestroy(stream);
    begin=6;x=2.;
    if(publishUploadedDonorBounds(&s,g)||!visible(true)||storage!=s.reception.donorStorage)return 7;
    if(copyToHost(&box,readback.reception.donorBounds,1,"read rebuilt bounds")||box.contains(0.,0.,0.)||!box.contains(2.,0.,0.))return 8;
    release(s.reception.donorStorage);release(s.reception.mass);release(s.deviceState);
    std::puts("PASS: optional cache, invalidation and same-address geometry replacement");
}

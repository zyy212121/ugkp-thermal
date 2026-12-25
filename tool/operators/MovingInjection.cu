#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "BoundaryInjectionApi.H"
#include "ParticleSamplingHistory.H"
#include <cmath>
#include <iostream>
#include <stdexcept>

using ugkp::gpu::geometry::Point;
constexpr int samples=131072;
struct Trial {
    int sourceFace[2]{1,0},sourceCell[2]{0,1};
    double Cx[2]{},Cy[2]{},Cz[2]{},faceCx[2]{},faceCy[2]{},faceCz[2]{};
    double sourcePx[2]{},sourcePy[2]{},sourcePz[2]{};
    GpuReal Sfx[2]{},Sfy[2]{},Sfz[2]{};
    int offsets[3]{0,2,8},vertices[8]{0,1,2,4,7,5,0,1},scratch[8]{},counts[2]{};
    ugkwp::BoundaryInjectionTriangle triangles[8]{};
    ugkwp::BoundaryInjectionStorage boundaryInjection;
    Point points[8]{};
    int errors=0,upper=0;
};

__host__ __device__ void place(Trial& s,int step) {
    const double w=step?4:2;
    const double x[6]={0,w,w,1,1,0},y[6]={0,0,1,1,2,2};
    for(int i=0;i<6;++i){
        s.points[s.vertices[i+2]]=step?Point{7+x[i]+.25*y[i],-3+y[i],5+x[i]+.25*y[i]}
            :Point{x[i],y[i],0};
    }
    const Point a=step?Point{8,-2.5,6}:Point{.5,.5,0};
    for(int f=0;f<2;++f){
        s.faceCx[f]=a.x;s.faceCy[f]=a.y;s.faceCz[f]=a.z;
        s.Sfx[f]=step?-5:0;s.Sfy[f]=0;s.Sfz[f]=step?5:3;
        s.Cx[f]=a.x+(step?.25:0);s.Cy[f]=a.y;s.Cz[f]=a.z-.25;
    }
}

template<bool moved,bool endpoint=moved> __global__ void prepare(Trial* data) {
    Trial& s=*data;
    s.boundaryInjection={s.offsets,s.vertices,s.scratch,s.counts,8,s.triangles};
    if constexpr(moved)place(s,1);
    for(int j=0;j<2;++j)ugkwp::rebuildBoundaryInjectionSource<moved>(s,j,s.points);
    if(s.counts[0]||s.counts[1]!=4)++s.errors;
    const double area=s.triangles[5].cumulativeArea;
    const double expected=endpoint?5*::sqrt(2.):3.;
    if(::fabs(area-expected)>1.e-12)++s.errors;
    double x=s.sourcePx[0],y=s.sourcePy[0],z=s.sourcePz[0];
    if(ugkwp::sampleBoundaryInjection(s.triangles,0,s.counts[0],1,x,y,z))++s.errors;
    if(endpoint?(x!=8+.25e-6||y!=-2.5||z!=6-.25e-6):(x!=.5||y!=.5||z!=-.125e-6))++s.errors;
}

__global__ void check(Trial* moved,Trial* restart) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=samples)return;
    using ugkp::exchange::injectedParticleId;
    using ugkwp::injectionPositionSeed;
    const auto identity=injectedParticleId(13,i);
    const auto seed=injectionPositionSeed(934519,identity);
    if (seed==injectionPositionSeed(934520,identity)
        || seed==injectionPositionSeed(934519,injectedParticleId(13,i+1))
        || seed==injectionPositionSeed(934519,injectedParticleId(14,i))
        || seed==injectionPositionSeed(934519,injectedParticleId(13,(1ull<<32)+i)))
        atomicAdd(&moved->errors,1);
    double x=0,y=0,z=0,a=0,b=0,c=0;
    if(!ugkwp::sampleBoundaryInjection(moved->triangles,2,6,seed,x,y,z)
        ||!ugkwp::sampleBoundaryInjection(restart->triangles,2,6,seed,a,b,c)
        ||x!=a||y!=b||z!=c||::fabs(x-z-2-.5e-6)>1.e-12)atomicAdd(&moved->errors,1);
    const double v=y+3,u=x-7-.25*v-.25e-6;
    if(!(u>=0&&u<=4&&v>=0&&v<=2&&(u<=1||v<=1)))atomicAdd(&moved->errors,1);
    if(v>1)atomicAdd(&moved->upper,1);
}

void ensure(cudaError_t rc){if(rc!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(rc));}

int main() {
    Trial initial{},reloaded{};
    place(initial,0);place(reloaded,1);
    for(int j=0;j<2;++j) {
        initial.sourcePx[j]=.5;initial.sourcePy[j]=.5;initial.sourcePz[j]=-.125e-6;
        reloaded.sourcePx[j]=8+.25e-6;reloaded.sourcePy[j]=-2.5;reloaded.sourcePz[j]=6-.25e-6;
    }
    Trial* data=nullptr;
    ensure(cudaMalloc(&data,2*sizeof(Trial)));
    ensure(cudaMemcpy(data,&initial,sizeof(Trial),cudaMemcpyHostToDevice));
    ensure(cudaMemcpy(data+1,&reloaded,sizeof(Trial),cudaMemcpyHostToDevice));
    prepare<false><<<1,1>>>(data);
    prepare<true><<<1,1>>>(data);
    prepare<false,true><<<1,1>>>(data+1);
    check<<<samples/128,128>>>(data,data+1);
    ensure(cudaGetLastError());
    ensure(cudaMemcpy(&initial,data,sizeof(Trial),cudaMemcpyDeviceToHost));
    ensure(cudaMemcpy(&reloaded,data+1,sizeof(Trial),cudaMemcpyDeviceToHost));
    ensure(cudaFree(data));
    const double p=double(initial.upper)/samples;
    std::cout<<"moving source samples "<<samples<<" upper fraction "<<p
        <<" faults "<<initial.errors<<" "<<reloaded.errors<<'\n';
    return initial.errors||reloaded.errors||std::abs(p-.2)>.006;
}

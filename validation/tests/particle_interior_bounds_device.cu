#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include "PackingReception.H"

struct DeviceState {
    ugkp::PackingReception reception;
    int cellPlaneStart[1],cellPlaneCount[1];
    double cellLength[1],Cx[1],Cy[1],Cz[1];
    double planeNx[6],planeNy[6],planeNz[6],planeD[6];
};
template<class T> __device__ T clampMin(T x,T l){return x<l?l:x;}
template<class T> __device__ T clampRange(T x,T l,T h){return x<l?l:(x>h?h:x);}
#include "operators/pointInsideCell.cuh"
using Box=ugkp::particleTracking::InteriorBounds;
struct Example {DeviceState s;Box published;unsigned rng;};
__host__ __device__ double sample(unsigned& i){i=i*1664525u+1013904223u;return double(i)/2147483648.-1.;}
Example prepare(unsigned i){
    Example e{};auto& s=e.s;auto& rng=e.rng;rng=i+17;
    s.cellPlaneCount[0]=6;s.cellLength[0]=1.;
    const double h=i%3==0?1e9:(i%3==1?1e-9:0.);s.Cx[0]=h;s.Cy[0]=-h;s.Cz[0]=h;
    for(int p=0;p<6;++p){
        double a=.25*sample(rng),b=.25*sample(rng),c=.25*sample(rng);
        double sign=p%2?-1.:1.;if(p/2==0)a=sign;else if(p/2==1)b=sign;else c=sign;
        s.planeNx[p]=a;s.planeNy[p]=b;s.planeNz[p]=c;s.planeD[p]=(a*h-b*h+c*h)+double(1+p/2);
    }
    if(i%23==0)s.planeD[0]=std::nan("");
    if(i%29==0)s.cellLength[0]=std::nan("");
    e.published=ugkp::particleTracking::buildInteriorBounds(s,0);return e;
}
__global__ void compare(const Example* cases,int* counts){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const Example e=cases[i];DeviceState s=e.s;auto rng=e.rng;auto box=e.published;
    const double h=s.Cx[0],a=h+sample(rng),b=-h+sample(rng),c=h+sample(rng);
    double x=h+2.*sample(rng),y=-h+3.*sample(rng),z=h+4.*sample(rng);
    if(i%7==0){x=nextafter(box.x1,box.x0);y=-h;z=h;}
    if(i%11==0){x=box.x1;y=-h;z=h;}if(i%31==0)y=nan("");
    int p0=-2,p1=-2;double t0=-2,t1=-2;
    const bool old=segmentEndpointInside(s,0,a,b,c,x,y,z,p0,t0);
    s.reception.donorBounds=&box;
    const bool newer=segmentEndpointInside(s,0,a,b,c,x,y,z,p1,t1);
    if(old!=newer||p0!=p1||t0!=t1)atomicAdd(counts,1);
    atomicAdd(counts+1+int(box.contains(x,y,z)),1);
}
int main(){
    constexpr int n=65536;std::vector<Example> cases;cases.reserve(n);
    for(int i=0;i<n;++i)cases.push_back(prepare(i));
    int* p=nullptr;int result[3]={};Example* dev=nullptr;
    if(cudaMalloc(&dev,n*sizeof(Example))!=cudaSuccess || cudaMemcpy(dev,cases.data(),n*sizeof(Example),cudaMemcpyHostToDevice)!=cudaSuccess)return 2;
    if(cudaMalloc(&p,sizeof(result))!=cudaSuccess||cudaMemset(p,0,sizeof(result))!=cudaSuccess)return 2;
    compare<<<n/128,128>>>(dev,p);
    if(cudaGetLastError()!=cudaSuccess||cudaMemcpy(result,p,sizeof(result),cudaMemcpyDeviceToHost)!=cudaSuccess)return 3;
    cudaFree(dev);cudaFree(p);
    std::printf("主机生成内盒 / GPU 判面：差异 %d，回退 %d，命中 %d\n",result[0],result[1],result[2]);
    return result[0]||!result[1]||!result[2]||result[1]+result[2]!=n;
}

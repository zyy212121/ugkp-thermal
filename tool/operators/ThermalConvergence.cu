#include "gpu/SolidThermalProperties.H"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace ugkp { namespace gpu {
#include "gpu/SolidThermalConvergence.cuh"
}}
using namespace ugkp::gpu;
using R=GpuReal;

static void checked(cudaError_t error){
    if(error!=cudaSuccess){
        std::fprintf(stderr,"%s\n",cudaGetErrorString(error));
        std::exit(1);
    }
}
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(int n){checked(cudaMalloc(&p,n*sizeof(T)));}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){checked(cudaFree(p));}
    void load(const T* q,int n){checked(cudaMemcpy(p,q,n*sizeof(T),cudaMemcpyHostToDevice));}
    T value(){T v;checked(cudaMemcpy(&v,p,sizeof(T),cudaMemcpyDeviceToHost));return v;}
};

int main(){
    constexpr int n=16393;
    std::vector<R> temp(n),old(n),heat(n),stored(n);
    std::vector<SolidThermalConvergence> parts(n);
    for(int i=0;i<n;++i){
        temp[i]=R(325+(i%307));old[i]=R(330+(i%133));
        heat[i]=R((i%97)-38);stored[i]=R((i%35)-9);
        parts[i].enthalpyChange.add(heat[i]);
        parts[i].interfaceEnergy.add(-heat[i]);
        parts[i].externalEnergy.add(stored[i]);
        parts[i].temperatureChange=temp[i];
        parts[i].surfaceChange=old[i];
        parts[i].cellChanged=i==31;
        parts[i].boundaryChanged=i==511;
    }
    Buffer<R> t(n),u(n),h(n),previous(n);
    t.load(temp.data(),n);u.load(old.data(),n);h.load(heat.data(),n);
    Buffer<SolidContactConvergence> partial(n),result(1);
    Buffer<SolidThermalConvergence> sums(n),total(1);
    sums.load(parts.data(),n);
    int tests=0;
    for(int width : {1,7,31,32,33,48,64,97,128,256}){
        for(int count : {0,1,7,31,32,33,89,512,2049,n}){
            previous.load(stored.data(),n);
            const int a=count/2,b=count,blocks=(count+width-1)/width;
            const auto shared=width*sizeof(SolidContactConvergence);
            R change=0,difference=0,scale=1,sum=0,exterior=0,peak=0,edge=0;
            for(int i=0;i<count;++i){
                change=std::max(change,std::fabs(temp[i]-old[i])/std::max(temp[i],old[i]));
                difference+=std::fabs(heat[i]-stored[i]);scale+=std::fabs(heat[i]);
                sum+=heat[i];exterior+=stored[i];peak=std::max(peak,temp[i]);edge=std::max(edge,old[i]);
            }
            for(int repeat=0;repeat<2;++repeat){
                if(blocks)contactConvergenceParts<<<blocks,width,shared>>>(
                    a,b,t.p,u.p,u.p,t.p,h.p,previous.p,partial.p);
                contactConvergenceFinish<<<1,width,shared>>>(blocks,partial.p,result.p);
                checked(cudaGetLastError());
                const auto r=result.value();
                if(std::abs(r.temperatureChange-change)>2*std::numeric_limits<R>::epsilon()
                   ||r.energyDifference!=(repeat?0:difference)||r.energyScale!=scale){
                    std::fprintf(stderr,"contact width=%d count=%d repeat=%d\n",width,count,repeat);
                    return 1;
                }
                ++tests;
            }
            thermalConvergenceFinish<<<1,width,width*sizeof(SolidThermalConvergence)>>>(count,sums.p,total.p);
            checked(cudaGetLastError());
            const auto v=total.value();
            if(v.enthalpyChange.binary64()!=sum||v.interfaceEnergy.binary64()!=-sum
               ||v.externalEnergy.binary64()!=exterior||v.temperatureChange!=peak||v.surfaceChange!=edge
               ||v.cellChanged!=(count>31)||v.boundaryChanged!=(count>511)){
                std::fprintf(stderr,"thermal width=%d count=%d\n",width,count);
                return 1;
            }
            ++tests;
        }
    }
    std::printf("thermal reduction fp=%d cases=%d PASS\n",int(8*sizeof(R)),tests);
}

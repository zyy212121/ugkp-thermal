#pragma once
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>
#include <string>
#endif


namespace ugkp { namespace gpu {
struct WorkPlan {
    int cellBlockThreads=128,faceBlockThreads=128;
    int particleBlockThreads=128,reductionBlockThreads=128;
    int sparseBlockThreads=128,radiationBlockThreads=128;
    int thermalBlockThreads=128,materialBlockThreads=128;
    int coldWallBlockThreads=128;
    int contactBlockThreads=256;
    int boundaryFaceLevel=1;
    bool operator==(const WorkPlan& b) const {
        return cellBlockThreads==b.cellBlockThreads && faceBlockThreads==b.faceBlockThreads
            && particleBlockThreads==b.particleBlockThreads && reductionBlockThreads==b.reductionBlockThreads
            && sparseBlockThreads==b.sparseBlockThreads && radiationBlockThreads==b.radiationBlockThreads
            && thermalBlockThreads==b.thermalBlockThreads && materialBlockThreads==b.materialBlockThreads
            && coldWallBlockThreads==b.coldWallBlockThreads
            && contactBlockThreads==b.contactBlockThreads
            && boundaryFaceLevel==b.boundaryFaceLevel;
    }
};
inline WorkPlan& workPlan() { static WorkPlan value; return value; }
void fitChtGasBlocks(WorkPlan&,int);
void fitSolidThermalBlocks(WorkPlan&);
void fitGeometryBlocks(WorkPlan&);
void fitRadiationBlocks(WorkPlan&);
void fitAnchorBlocks(WorkPlan&);
#ifdef __CUDACC__
template<class Kernel>
inline cudaError_t fitResidentBlock(const char* key,int& threads,Kernel kernel,int& resident,int group=1,
    std::size_t sharedPerThread=0){
    if(threads<group||threads%group)return cudaErrorInvalidConfiguration;
    int width=threads,sharedLimit=threads;
    if(sharedPerThread){
        cudaFuncAttributes attr{};
        const auto status=cudaFuncGetAttributes(&attr,kernel);
        if(status!=cudaSuccess)return status;
        sharedLimit=int(attr.maxDynamicSharedSizeBytes/sharedPerThread);
    }
    for(;;){
        if(width<=sharedLimit){
            const auto status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,width,width*sharedPerThread);
            if(status!=cudaSuccess)return status;
            if(resident>0)break;
        }
        if(width<=group)return cudaErrorLaunchOutOfResources;
        int next=group;
        while(next*2<width)next*=2;
        width=next;
    }
    if(width!=threads){
        std::fflush(stdout);
        std::fprintf(stderr,"GPU launch adjustment %s requested=%d effective=%d (zero occupancy)\n",key,threads,width);
        threads=width;
    }
    return cudaSuccess;
}
template<class Kernel>
inline void fitWorkBlock(const char* key,int& threads,Kernel kernel,std::size_t sharedPerThread=0){
    int resident=0;
    const auto status=fitResidentBlock(key,threads,kernel,resident,1,sharedPerThread);
    if(status!=cudaSuccess)throw std::runtime_error(std::string(key)+": "+cudaGetErrorString(status));
}
#endif
}}

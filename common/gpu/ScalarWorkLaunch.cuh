#ifndef UGKP_GPU_SCALAR_WORK_LAUNCH_CUH
#define UGKP_GPU_SCALAR_WORK_LAUNCH_CUH
#include <cuda_runtime.h>
#include <algorithm>
#include "WorkPlan.H"
#include "KernelResources.cuh"
namespace ugkp { namespace gpu {
struct ScalarWorkLaunch {int blocks=0,threads=1,workersPerBlock=1;};




inline ScalarWorkLaunch scalarWorkShape(int workers,int threads,int sms,int perSm){
    ScalarWorkLaunch q;q.threads=threads;
    if(workers<=0)return q;
    const long long resident=std::max(1LL,static_cast<long long>(sms)*perSm);
    q.workersPerBlock=int(std::min(static_cast<long long>(threads),
        std::max(1LL,(static_cast<long long>(workers)+resident-1)/resident)));
    q.blocks=int((static_cast<long long>(workers)+q.workersPerBlock-1)/q.workersPerBlock);
    return q;
}
template<class Kernel>
cudaError_t scalarWorkLaunch(Kernel kernel,int workers,ScalarWorkLaunch& launch){
    launch={};if(workers<=0)return cudaSuccess;
    const int threads=workPlan().materialBlockThreads;
    KernelResources resources;
    const auto error = kernelResources(kernel, threads, 0, resources);
    if (error != cudaSuccess) return error;
    launch = scalarWorkShape(workers, threads, resources.multiprocessors, resources.blocksPerMultiprocessor);
    return cudaSuccess;
}
}}
#endif

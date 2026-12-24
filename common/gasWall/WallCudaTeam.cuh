#pragma once
#include "../GpuPrecisionTypes.H"
#include "WallExecution.H"
#include "../gpu/WarpReduction.cuh"
namespace ugkwp { namespace gaswall { namespace detail {


struct CudaWallTeam {
    static constexpr int width=wallWarpWidth;
    static constexpr unsigned mask=0xffffffffu;
    __device__ double readLane(double value,int lane)const{return __shfl_sync(mask,value,lane);}
    __device__ int rank()const{return int(threadIdx.x);}
    __device__ int size()const{return width;}
    __device__ bool leader()const{return threadIdx.x==0;}
    __device__ void sync()const{__syncwarp(mask);}
    __device__ bool all(bool value)const{


        sync();return __all_sync(mask,int(value))!=0;
    }
    __device__ bool broadcast(bool value)const{
        sync();return __shfl_sync(mask,int(value),0)!=0;
    }
    template<class T> __device__ T sum(T value)const{
        return ugkp::gpu::fullWarpSum(value);
    }
    __device__ GpuReal maximum(GpuReal value)const{
        for(int offset=16;offset;offset/=2){GpuReal other=__shfl_down_sync(mask,value,offset);value=value>other?value:other;}
        return __shfl_sync(mask,value,0);
    }
    __device__ GpuReal broadcast(GpuReal value)const{
        sync();return __shfl_sync(mask,value,0);
    }
};

}}}

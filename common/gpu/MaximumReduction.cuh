#pragma once
#include "MaximumStatus.H"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace ugkp { namespace gpu {

inline int maximumParts(int count,int block)
{
    return count>0 ? 1+(count-1)/block : 1;
}

namespace maximumDetail {

// fmax alone suppresses an isolated NaN. All three callers require a
// nonfinite input to reach their existing diagnostic after reduction.
template<class R> __device__ inline R merge(R a,R b)
{
    return std::isnan(a) ? a : std::isnan(b) ? b : std::fmax(a,b);
}
__device__ inline MaximumStatus merge(MaximumStatus a,MaximumStatus b)
{
    return {merge(a.value,b.value),a.unavailable|b.unavailable};
}
template<class R> __device__ inline R down(unsigned mask,R v,int delta)
{
    return __shfl_down_sync(mask,v,delta);
}
__device__ inline MaximumStatus down(unsigned mask,MaximumStatus v,int delta)
{
    return {down(mask,v.value,delta),down(mask,v.unavailable,delta)};
}
template<class R> __device__ inline R warpMaximum(R value,int lane,int width)
{
    const unsigned mask=0xffffffffu>>(32-width);
    #pragma unroll
    for(int step=16;step;step>>=1) {
        const R other=down(mask,value,step);
        if(lane+step<width)value=merge(value,other);
    }
    return value;
}

// Each component occupies one contiguous row. The second pass reads the
// same layout with one block per row and an arbitrary number of partials.
template<class Input,class Output>
__global__ void reduce(const Input* values,int count,Output* result,
    const int* status,int unavailableCode)
{
    __shared__ Output partial[32];
    const int t=threadIdx.x,lane=t%32,warp=t/32;
    const int block=blockDim.x,warps=(block+31)/32;
    const auto offset=std::size_t(blockIdx.y)*count;
    const auto stride=std::size_t(gridDim.x)*block;
    Output v;
    if constexpr(std::is_same_v<Output,MaximumStatus>)v={-INFINITY,0};
    else v=-INFINITY;
    for(auto i=std::size_t(blockIdx.x)*block+t;i<std::size_t(count);i+=stride) {
        if constexpr(std::is_same_v<Output,MaximumStatus> && !std::is_same_v<Input,Output>) {
            v=merge(v,{double(values[offset+i]),status && status[offset+i]==unavailableCode});
        } else v=merge(v,Output(values[offset+i]));
    }
    v=warpMaximum(v,lane,min(32,block-32*warp));
    if(!lane)partial[warp]=v;
    __syncthreads();
    if(t<warps) {
        v=warpMaximum(partial[t],t,warps);
        if(!t)result[std::size_t(blockIdx.y)*gridDim.x+blockIdx.x]=v;
    }
}

} // namespace maximumDetail

// Reserve (parts+1)*components entries before graph capture. The last row
// of results starts at workspace + parts*components, also for one part.
template<class Input,class Output>
inline cudaError_t reduceMaximum(const Input* values,int count,int components,int block,
    int parts,Output* workspace,cudaStream_t stream,const int* status=nullptr,int unavailableCode=0)
{
    if(count<0||components<1||block<1||block>1024||parts<1)return cudaErrorInvalidValue;
    auto* result=workspace+std::size_t(parts)*components;
    maximumDetail::reduce<<<dim3(parts,components),block,0,stream>>>(
        values,count,parts==1?result:workspace,status,unavailableCode);
    const auto first=cudaGetLastError();
    if(first!=cudaSuccess||parts==1)return first;
    maximumDetail::reduce<<<dim3(1,components),block,0,stream>>>(
        workspace,parts,result,nullptr,0);
    return cudaGetLastError();
}

}} // namespace ugkp::gpu

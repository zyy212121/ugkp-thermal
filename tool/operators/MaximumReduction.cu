#include "GpuPrecisionTypes.H"
#include "gpu/MaximumReduction.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <limits>

namespace {
using namespace ugkp::gpu;
void check(cudaError_t result)
{
    if(result!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(result));
}
template<class T>
struct Buffer {
    T* p=nullptr;
    explicit Buffer(std::size_t n){check(cudaMalloc(&p,sizeof(T)*n));}
    ~Buffer(){cudaFree(p);}
};
template<class R>void equal(R a,R b)
{
    if(a!=b&&!(std::isnan(a)&&std::isnan(b)))
        throw std::runtime_error("maximum result differs from CPU");
}
int run(int n,int block,int parts)
{
    constexpr int components=4;
    const auto total=std::size_t(n)*components;
    std::vector<GpuReal> values(total);
    std::vector<int> flags(total,0);
    for(std::size_t i=0;i<total;++i)values[i]=-GpuReal(1+(i*3709)%701);
    values[n-1]=std::nextafter(GpuReal(7919),GpuReal(7920));
    flags[0]=4;
    values[n+n/2]=std::numeric_limits<GpuReal>::quiet_NaN();
    values[3*n-1]=std::numeric_limits<GpuReal>::infinity();
    flags[2*n+n/3]=3;
    const auto offset=std::size_t(components)*parts;
    Buffer<GpuReal> in(total),residual(offset+components),flux(components);
    Buffer<MaximumStatus> checked(offset+components);
    Buffer<double> plain(offset+components);
    Buffer<int> status(total);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
    check(reduceMaximum(in.p,n,components,block,parts,residual.p,stream));
    check(reduceMaximumInto(in.p,n,components,block,parts,residual.p,flux.p,stream));
    check(reduceMaximum(in.p,n,components,block,parts,plain.p,stream));
    check(reduceMaximum(in.p,n,components,block,parts,checked.p,stream,status.p,4));
    check(cudaStreamEndCapture(stream,&graph));
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec,graph,0));
    for(int pass=0;pass<3;++pass) {
        if(pass) {
            std::reverse(values.begin(),values.end());
            std::fill(flags.begin(),flags.end(),0);
            if(pass==1)flags[3*n+n/2]=4;
        }
        check(cudaMemcpyAsync(in.p,values.data(),total*sizeof(GpuReal),cudaMemcpyHostToDevice,stream));
        check(cudaMemcpyAsync(status.p,flags.data(),total*sizeof(int),cudaMemcpyHostToDevice,stream));
        check(cudaGraphLaunch(exec,stream));
        check(cudaStreamSynchronize(stream));
        GpuReal gas[components],separate[components];MaximumStatus coupled[components];double step[components];
        check(cudaMemcpy(gas,residual.p+offset,sizeof(gas),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(separate,flux.p,sizeof(separate),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(coupled,checked.p+offset,sizeof(coupled),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(step,plain.p+offset,sizeof(step),cudaMemcpyDeviceToHost));
        for(int k=0;k<components;++k) {
            double reference=-INFINITY;
            bool invalid=false;
            for(int i=k*n;i<(k+1)*n;++i) {
                if(std::isnan(values[i])||values[i]>reference)reference=values[i];
                invalid|=flags[i]==4;
            }
            equal(double(gas[k]),reference);
            equal(double(separate[k]),reference);
            equal(step[k],reference);
            equal(coupled[k].value,reference);
            if(coupled[k].unavailable!=invalid)throw std::runtime_error("lost cell status");
        }
    }
    check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
    return 3;
}
}
int main()
{
    int graphs=0;
    for(int block:{1,7,31,32,33,63,96,127,128,192,255,256,320,512,1024})
        for(int n:{1,block+1,4099,65539}) {
            const int parts=ugkp::gpu::maximumParts(n,block);
            graphs+=run(n,block,parts);
            if(parts>13)graphs+=run(n,block,13);
        }
    graphs+=run(1103779,256,ugkp::gpu::maximumParts(1103779,256));
    std::printf("maximum fp=%zu columns=4 graph_replays=%d PASS\n",8*sizeof(GpuReal),graphs);
}

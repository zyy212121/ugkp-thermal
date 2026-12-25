// Compile as a standalone test to exercise private storage growth and graph reuse.
#include "gpu/SparseConjugateGradient.cu"
#include <iostream>
namespace ugkp::gpu {
static void checkCondition(bool ok,int line){
    if(!ok)throw std::runtime_error("V-cycle storage regression at "+std::to_string(line));
}
#define require(value) checkCondition(value,__LINE__)
static void verifyChain(VCycle<GpuReal>& cycle,int expected){
    auto node=&cycle.pool.ptr->initial[0];
    for(int i=0;i<expected;++i){
        VcPoolBlock block{};
        require(node!=nullptr);
        const auto stream=cycle.poolUploadStream;
        checked(cudaMemcpyAsync(&block,node,sizeof(block),cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        require(block.data && block.capacity>=cycle.poolChunkBytes && !block.used);
        require(reinterpret_cast<std::uintptr_t>(block.data)%256==0);
        if(i<2)require(block.data==cycle.initialData.ptr+i*cycle.poolChunkBytes);
        else require(block.data==cycle.poolBlocks[i-2].data);
        const unsigned char marker=static_cast<unsigned char>(i+1);
        unsigned char readback=0;
        checked(cudaMemsetAsync(block.data,marker,1,stream));
        checked(cudaMemcpyAsync(&readback,block.data,1,cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        require(readback==marker);
        node=block.next;
    }
    require(!node);
}
static void checkStorage(){
    PinnedTransferQueue transfers;
    VCycle<GpuReal> cycle;
    for(int n:{512,8192,512}){
        std::vector<int> offsets(n+1),columns(n);
        std::iota(offsets.begin(),offsets.end(),0);
        std::iota(columns.begin(),columns.end(),0);
        cycle.build(offsets,columns,transfers);
        verifyChain(cycle,2);
        for(int i=1;i<=2;++i){
            checked(cycle.appendPoolBlock(cycle.poolChunkBytes+i));
            verifyChain(cycle,2+i);
        }
    }
}
static void checkSolve(){
    SparseConjugateGradient solver;
    for(int n:{512,4096,512}){
        std::vector<int> owner(n-1),neighbour(n-1);
        std::iota(owner.begin(),owner.end(),0);
        std::iota(neighbour.begin(),neighbour.end(),1);
        std::vector<double> diagonal(n,4),off(n-1,-1),rhs(n),x(n);
        SparseLduView matrix{n,n-1,0,owner.data(),neighbour.data(),nullptr,nullptr,
            diagonal.data(),off.data(),off.data(),rhs.data()};
        for(int pass=0;pass<2;++pass){
            auto exact=[&](int i){return i<0||i>=n?0.:1.+((i+pass)%7)*.125;};
            for(int i=0;i<n;++i)rhs[i]=4*exact(i)-exact(i-1)-exact(i+1);
            std::fill(x.begin(),x.end(),0.);
            ConjugateGradientControls controls;
            controls.tolerance=GpuReal(1e-8);
            const auto report=solver.solveLdu(matrix,x.data(),controls);
            require(report.converged && !report.singular && !report.preconditionerFallbackBlocks);
            for(int i=0;i<n;++i)require(std::abs(x[i]-exact(i))<1e-4);
        }
    }
}
}
#undef require
int main(){
    ugkp::gpu::checkStorage();
    ugkp::gpu::checkSolve();
    std::cout<<"V-cycle growth, rebuild and six solves passed\n";
}

#pragma once
#include "../gasNumerics/ParabolicDefect.H"
#include "../GpuPrecisionTypes.H"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace ugkp { namespace gpu {

// Owned by a graph or a coupled backend. Allocate before capture. The view
// copied into launch parameters stays valid across every replay of the graph.
class ParabolicStorage {
    void* data_=nullptr;
    std::size_t bytes_=0;
    int parallelism_=0;

    static void check(cudaError_t error) {
        if(error!=cudaSuccess)
            throw std::runtime_error(std::string("parabolic transport storage: ")+cudaGetErrorString(error));
    }
public:
    ParabolicStorage()=default;
    ParabolicStorage(const ParabolicStorage&)=delete;
    void operator=(const ParabolicStorage&)=delete;
    ~ParabolicStorage(){if(data_)cudaFree(data_);}
    ugkwp::transport::DefectView<GpuReal> prepare(int n,int interior,int block) {
        using namespace ugkwp::transport;
        using R=GpuReal;
        if(n<=0 || interior<0 || block<=0)
            throw std::runtime_error("invalid parabolic transport dimensions");
        const auto bytes=sizeof(R)*std::size_t(interior)+
            std::size_t(n)*(sizeof(DefectRate<R>)+sizeof(DefectWeight<R>)+3*sizeof(SpecificIncrement<R>))
            +(std::size_t(n)*2+1)*sizeof(int);
        if(!parallelism_) {
            int device=0,sms=0,threads=0;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
            check(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device));
            parallelism_=sms*threads;
        }
        if(bytes>bytes_) {
            void* data=nullptr;check(cudaMalloc(&data,bytes));
            std::swap(data,data_);bytes_=bytes;
            if(data)check(cudaFree(data));
        }
        DefectView<R> view;
        view.edge=static_cast<R*>(data_);
        view.rate=reinterpret_cast<DefectRate<R>*>(view.edge+interior);
        view.weight=reinterpret_cast<DefectWeight<R>*>(view.rate+n);
        view.rhs=reinterpret_cast<SpecificIncrement<R>*>(view.weight+n);
        view.a=view.rhs+n;view.b=view.a+n;
        view.count=reinterpret_cast<int*>(view.b+n);
        view.marked=view.count+1;
        view.cells=view.marked+n;
        view.gridLimit=(parallelism_+block-1)/block;
        return view;
    }
};

}} // namespace ugkp::gpu

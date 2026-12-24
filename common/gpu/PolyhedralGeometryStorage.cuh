#pragma once
#include "PinnedTransferQueue.cuh"
#include <stdexcept>
#include <string>
namespace ugkp { namespace gpu { namespace geometry { namespace {
void checked(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(std::string("CUDA polyhedral geometry: ")+cudaGetErrorString(status));}
template<class T> struct Array {
    T* pointer=nullptr;std::size_t capacity=0;
    ~Array(){if(pointer)cudaFree(pointer);}
    Array()=default;Array(const Array&)=delete;Array& operator=(const Array&)=delete;
    void reserve(std::size_t count){if(count<=capacity)return;T* next=nullptr;checked(cudaMalloc(reinterpret_cast<void**>(&next),count*sizeof(T)));
        if(pointer)cudaFree(pointer);pointer=next;capacity=count;}
    void upload(const std::vector<T>& value,PinnedTransferQueue& transfer){reserve(value.size());transfer.upload(pointer,value.data(),value.size()*sizeof(T));}
    void download(std::vector<T>& value,std::size_t count,PinnedTransferQueue& transfer){value.resize(count);transfer.download(value.data(),pointer,count*sizeof(T));}
};
}}}}

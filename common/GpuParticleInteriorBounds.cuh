#pragma once
#include <new>
#include <stdexcept>
#include <vector>

struct UploadedDonorGeometry
{
    const int *cellPlaneStart,*cellPlaneCount;
    const double *Cx,*Cy,*Cz,*cellLength,*planeNx,*planeNy,*planeNz,*planeD;
};

template<class State>
int setUploadedDonorBounds(State* s,ugkp::particleTracking::InteriorBounds* active)
{
    if(!s->reception.donorStorage && !active) return 0;
    if(copyToDevice(&s->deviceState->reception.donorBounds,&active,1,"publish particle donor bounds view")) return 1;
    s->reception.donorBounds=active;
    return 0;
}

template<class State>
int publishUploadedDonorBounds(State* s,const UploadedDonorGeometry& geometry)
{
    using Box=ugkp::particleTracking::InteriorBounds;
    if(!s->reception.mass || s->particleCapacity<=0 || s->nCells<=0) return 0;
    auto& storage=s->reception.donorStorage;
    if(!storage)
    {
        int current=-1;cudaPointerAttributes owner{};
        auto err=cudaGetDevice(&current);
        if(err==cudaSuccess) err=cudaPointerGetAttributes(&owner,s->deviceState);
        if(err!=cudaSuccess){setLastError("query particle donor storage device",err);return 1;}
        if(current!=owner.device) return 0;
        err=cudaMalloc(reinterpret_cast<void**>(&storage),sizeof(Box)*size_t(s->nCells));
        if(err==cudaErrorMemoryAllocation){cudaGetLastError();storage=nullptr;return 0;}
        if(err!=cudaSuccess){setLastError("allocate particle donor bounds",err);return 1;}
    }
    std::vector<Box> bounds;
    try { bounds.resize(size_t(s->nCells)); }
    catch(const std::bad_alloc&){return 0;}
    catch(const std::length_error&){return 0;}
    for(int c=0;c<s->nCells;++c) bounds[c]=ugkp::particleTracking::buildInteriorBounds(geometry,c);
    if(copyToDevice(storage,bounds.data(),bounds.size(),"upload particle donor bounds")) return 1;
    return setUploadedDonorBounds(s,storage);
}

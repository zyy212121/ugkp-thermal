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
    size_t bytes=sizeof(Box)*size_t(s->nCells);
#if GPU_OPERATOR_THERMAL
    if constexpr (sizeof(GPU_OPERATOR_REAL)==sizeof(float))
        bytes+=sizeof(ugkp::packingPreview::Plane)*(size_t(s->nCellPlanes)+1);
#endif
    if(!storage)
    {
        int current=-1;cudaPointerAttributes owner{};
        auto err=cudaGetDevice(&current);
        if(err==cudaSuccess) err=cudaPointerGetAttributes(&owner,s->deviceState);
        if(err!=cudaSuccess){setLastError("query particle donor storage device",err);return 1;}
        if(current!=owner.device) return 0;
        err=cudaMalloc(reinterpret_cast<void**>(&storage),bytes);
        if(err==cudaErrorMemoryAllocation){cudaGetLastError();storage=nullptr;return 0;}
        if(err!=cudaSuccess){setLastError("allocate particle donor bounds",err);return 1;}
    }
    std::vector<Box> bounds;
    try { bounds.resize(size_t(s->nCells)); }
    catch(const std::bad_alloc&){return 0;}
    catch(const std::length_error&){return 0;}
    for(int c=0;c<s->nCells;++c) bounds[c]=ugkp::particleTracking::buildInteriorBounds(geometry,c);
    if(copyToDevice(storage,bounds.data(),bounds.size(),"upload particle donor bounds")) return 1;
#if GPU_OPERATOR_THERMAL
    if constexpr (sizeof(GPU_OPERATOR_REAL)==sizeof(float))
    {
        using Plane=ugkp::packingPreview::Plane;
        std::vector<Plane> packed;
        try { packed.resize(size_t(s->nCellPlanes)+1); }
        catch(const std::bad_alloc&){return 0;}
        catch(const std::length_error&){return 0;}
        if(!ugkp::packingPreview::build(packed.data(),geometry,s->nCells,s->nCellPlanes)) return 0;
        auto* target=ugkp::packingPreview::records(storage,s->nCells);
        if(copyToDevice(target,packed.data(),packed.size(),"upload packing preview planes")) return 1;
    }
#endif
    return setUploadedDonorBounds(s,storage);
}

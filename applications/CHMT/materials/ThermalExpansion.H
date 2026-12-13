#pragma once
#include "mesh/SolidComponents.H"
namespace chmt {
struct MaterialBackend;
struct FreeBodyTotals {double sum[5];};
bool gpuFreeExpansion(MaterialBackend&,const std::vector<int>& component,int bodies,
    std::uint64_t hash,const SurfaceMesh&,
    std::vector<Real>& targets,std::vector<SolidQ>& inventory,std::string& error);
}

#ifndef CHMT_GPU_STATEVALIDATION_H
#define CHMT_GPU_STATEVALIDATION_H
#include "core/HostState.H"
#include "mesh/Geometry.H"
namespace chmt {
inline bool validateRuntimeState(const ModelConfig& model,HostState& h,std::string& error){
    const auto& p=model.physics;
    if(!h.gas.empty()&&!rebuildGeometry(h.gasMesh,error,p.diagnostics))return false;
    if(!h.solid.empty()&&!rebuildGeometry(h.solidMesh,error,p.diagnostics))return false;
    const std::size_t nf=h.surface.area.size(),ne=h.surface.edgeOwner.size();
    if(nf){
        if(h.surfaceFront.empty()){
            h.surfaceFront.resize(nf);for(std::size_t f=0;f<nf;++f){h.surfaceFront[f].area=h.surface.area[f];h.surfaceFront[f].normal=toPhysical(h.surface.normal[f]);}
        }
        if(h.surface.oldArea.empty())h.surface.oldArea=h.surface.area;
        if(h.surface.sweptEdgeArea.empty())h.surface.sweptEdgeArea.assign(ne,0);
        if(h.surface.meshVelocity.empty())h.surface.meshVelocity.assign(nf,Vec3{});
    }
    error.clear();return true;
}
}
#endif

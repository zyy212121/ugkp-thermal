#ifndef CHMT_RESTART_CHECKPOINT_H
#define CHMT_RESTART_CHECKPOINT_H
#include "core/HostState.H"
#include <stdexcept>
namespace chmt {
inline void bindConfiguredGasPatches(HostMesh& saved,const HostMesh& input){
    if(!input.gasBoundary)return;
    const auto size=saved.owner.size();
    if(input.gasBoundary->faces.size()!=size||saved.boundaryKind.size()!=size||saved.neighbour.size()!=size
        ||(!input.boundaryKind.empty()&&input.boundaryKind.size()!=size)
        ||(!input.owner.empty()&&(input.owner!=saved.owner||input.neighbour!=saved.neighbour
            ||input.faceOffsets!=saved.faceOffsets||input.facePoints!=saved.facePoints
            ||input.periodicPartner!=saved.periodicPartner)))
        throw std::runtime_error("checkpoint boundary topology differs from configured input");
    saved.gasBoundary=input.gasBoundary;
    if(!input.boundaryKind.empty()){
        const auto openOrSlip=[](BoundaryKind kind){
            return kind==BoundaryKind::Inlet||kind==BoundaryKind::Outlet||kind==BoundaryKind::Slip;
        };
        for(std::size_t f=0;f<size;++f){
            if(saved.neighbour[f]>=0||saved.boundaryKind[f]==input.boundaryKind[f])continue;
            if(!openOrSlip(input.boundaryKind[f])||!openOrSlip(saved.boundaryKind[f]))
                throw std::runtime_error("checkpoint patch kind differs from configured input");
            saved.boundaryKind[f]=input.boundaryKind[f];
        }
    }
    if(!input.sstPatchModes.empty()){
        if(input.boundarySst.size()!=size)
            throw std::runtime_error("checkpoint SST face count differs from configured input");
        saved.sstPatchModes=input.sstPatchModes;
        saved.boundarySst=input.boundarySst;
    }
}

bool writeCheckpoint(const std::string&,const ModelConfig&,const HostState&,std::string&);
bool readCheckpoint(const std::string&,const ModelConfig&,HostState&,std::string&);
}
#endif

#ifndef UGKP_GPU_FOAM_BOUNDARY_NUMBERING_H
#define UGKP_GPU_FOAM_BOUNDARY_NUMBERING_H
#include "BoundaryNumbering.H"
#include "fvMesh.H"
namespace ugkp { namespace gpu {
inline BoundaryNumbering foamBoundaryNumbering(const Foam::fvMesh& mesh){
    std::vector<BoundaryPatchExtent> patches;
    forAll(mesh.boundary(),patch){
        const auto& finiteVolume=mesh.boundary()[patch];const auto& poly=mesh.boundaryMesh()[patch];
        if(finiteVolume.size()){
            const auto& cells=finiteVolume.faceCells();const auto& meshCells=poly.faceCells();
            bool same=cells.size()==meshCells.size();
            for(Foam::label f=0;same&&f<cells.size();++f)same=cells[f]==meshCells[f];
            if(!same)FatalErrorInFunction<<"finite-volume patch "<<poly.name()<<" does not address the faces of its mesh patch"<<Foam::exit(Foam::FatalError);
        }
        patches.push_back({int(poly.start()),int(poly.size()),int(finiteVolume.size())});
    }
    try{return boundaryNumbering(mesh.nInternalFaces(),mesh.nFaces(),patches);}
    catch(const std::exception& error){FatalErrorInFunction<<error.what()<<" in mesh "<<mesh.name()<<Foam::exit(Foam::FatalError);}
    return {};
}
}}
#endif

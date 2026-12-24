#pragma once
#include "core/HostState.H"
#include "gasBoundary/FoamSstPatch.H"

namespace chmt { namespace io {
inline void importSstPatches(const Foam::fvMesh& mesh,const Foam::volScalarField& k,
    const Foam::volScalarField& omega,HostMesh& target)
{
    target.sstPatchModes.resize(mesh.boundaryMesh().size());
    for(int p=0;p<mesh.boundaryMesh().size();++p){
        const auto& patch=mesh.boundaryMesh()[p];
        const auto read=[&](const auto& field,int component,auto member){
            const auto input=ugkp::boundary::foam::sstPatch(field.boundaryField()[p]);
            target.sstPatchModes[p][component]=input.mode;
            for(int f=0;f<patch.size();++f){
                const int face=patch.start()+f;
                target.boundarySst[face].*member=target.boundaryKind[face]==BoundaryKind::Empty
                    ?field[target.owner[face]]:input.values[f];
            }
        };
        read(k,0,&SstPrimitive::k);
        read(omega,1,&SstPrimitive::omega);
    }
}
}}

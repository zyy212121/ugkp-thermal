#pragma once
#include "core/HostState.H"
#include "inletOutletFvPatchField.H"
#include "fvCFD.H"

namespace chmt { namespace io {
inline void importSstPatches(const Foam::fvMesh& mesh,const Foam::volScalarField& k,
    const Foam::volScalarField& omega,HostMesh& target)
{
    using Mixed=Foam::inletOutletFvPatchField<Foam::scalar>;
    target.sstPatchModes.resize(mesh.boundaryMesh().size());
    for(int p=0;p<mesh.boundaryMesh().size();++p){
        const auto& patch=mesh.boundaryMesh()[p];
        const auto read=[&](const auto& field,int component,auto member){
            const auto& values=field.boundaryField()[p];
            const auto* mixed=Foam::isA<Mixed>(values)?&Foam::refCast<const Mixed>(values):nullptr;
            target.sstPatchModes[p][component]=mixed?2:values.fixesValue()?1:0;
            for(int f=0;f<patch.size();++f){
                const int face=patch.start()+f;
                target.boundarySst[face].*member=target.boundaryKind[face]==BoundaryKind::Empty
                    ?field[target.owner[face]]:mixed?mixed->refValue()[f]:values[f];
            }
        };
        read(k,0,&SstPrimitive::k);
        read(omega,1,&SstPrimitive::omega);
    }
}
}}

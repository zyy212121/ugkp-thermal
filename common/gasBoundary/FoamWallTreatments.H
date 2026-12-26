#pragma once
#include "../gasWall/WallSelection.H"
#include "fvMesh.H"
#include "wallPolyPatch.H"

namespace Foam {

inline ugkwp::gaswall::WallFamily readWallFamily(const word& name)
{
    using ugkwp::gaswall::WallFamily;
    if(name=="lowRe") return WallFamily::LowRe;
    if(name=="wallFunction" || name=="wallfunc" || name=="compressibleWallFunction")
        return WallFamily::WallFunction;
    if(name=="boundaryLayer") return WallFamily::BoundaryLayer;
    FatalErrorInFunction<<"Unknown wallTreatment "<<name
        <<". Choose lowRe, wallFunction or boundaryLayer."<<exit(FatalError);
    return WallFamily::LowRe;
}

inline ugkwp::gaswall::WallSelection readWallTreatments(
    const dictionary& controls,const fvMesh& mesh,bool sst)
{
    using ugkwp::gaswall::WallFamily;
    const word fallback=controls.lookupOrDefault<word>("wallTreatment","lowRe");
    readWallFamily(fallback);
    const dictionary overrides=controls.subOrEmptyDict("wallTreatments");
    const auto& patches=mesh.boundaryMesh();
    List<word> names(patches.size(),fallback);
    forAllConstIter(dictionary,overrides,it)
    {
        const word key(it().keyword());
        const label patch=patches.findPatchID(key);
        if(patch<0 || !isA<wallPolyPatch>(patches[patch]))
            FatalErrorInFunction<<"wallTreatments requires an exact physical wall patch, got "
                <<key<<exit(FatalError);
        names[patch]=word(it().stream());
    }
    ugkwp::gaswall::WallSelection result;
    result.internal=mesh.nInternalFaces();
    result.boundary.assign(mesh.nFaces()-result.internal,-1);
    result.ownerFace.assign(mesh.nCells(),-1);
    bool selected=false;
    forAll(patches,p)
    {
        const auto& patch=patches[p];
        if(!isA<wallPolyPatch>(patch)) continue;
        const auto family=readWallFamily(names[p]);
        if(!sst && family==WallFamily::WallFunction)
            FatalErrorInFunction<<"wallFunction needs kOmegaSST on "<<patch.name()<<exit(FatalError);
        Info<<"GAS_WALL patch="<<patch.name()<<" faces="<<patch.size()
            <<" treatment="<<names[p]<<" default="<<fallback<<nl;
        if(patch.size())
        {
            result.mixed=result.mixed || (selected && family!=result.aggregate);
            if(int(family)>int(result.aggregate)) result.aggregate=family;
            selected=true;
        }
        forAll(patch,i)
        {
            const int f=patch.start()+i;
            result.boundary[f-result.internal]=int(family);
            int& owner=result.ownerFace[mesh.faceOwner()[f]];
            owner=owner==-1 ? f : -2;
            if(family==WallFamily::BoundaryLayer) result.layerFaces.push_back(f);
        }
    }
    return result;
}
}

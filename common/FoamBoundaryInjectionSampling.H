#pragma once
#include "BoundaryInjectionApi.H"
#include "FoamParticleInjectionVelocity.H"
#include "gasBoundary/FoamParticleTheta.H"
#include <limits>
#include <vector>
namespace Foam {

struct BoundaryInjectionGeometry {
    std::vector<int> offsets{0},vertices;
    std::vector<ugkp::gpu::geometry::Point> points;
    void append(const fvMesh& mesh,const label faceI) {
        const face& f=mesh.faces()[faceI];
        forAll(f,i) {
            const auto& p=mesh.points()[f[i]];
            vertices.push_back(int(points.size()));points.push_back({p.x(),p.y(),p.z()});
        }
        offsets.push_back(int(vertices.size()));
    }
    int upload(void* owner)const {
        return ugkwpGpuResidentStrictUploadBoundarySourceGeometry(owner,
            int(vertices.size()),offsets.data(),vertices.data(),int(points.size()),points.data());
    }
};

template<class Upload,class... Options>
void uploadFoamBoundarySources
(
    void* owner,const fvMesh& mesh,
    const volScalarField& epsS,const volVectorField& U,const volScalarField& theta,
    const scalar rhoSolid,const scalar injectionTp,const scalar TpMin,
    const ParticleInjectionVelocitySetting& velocity,
    const ugkp::boundary::foam::ParticleThetaProgram& thetaProgram,
    bool (*valid)(scalar),void (*check)(int,const char*),Upload upload,Options... options
)
{
    check(ugkwpGpuResidentStrictConfigureParticleInjectionVelocity
        (owner,velocity.specified,velocity.value.x(),velocity.value.y(),velocity.value.z()),
        "configure particle injection velocity");

    std::vector<label> patches;
    std::size_t count=0;
    forAll(mesh.boundaryMesh(),patchI)
    {
        const auto& patch=mesh.boundaryMesh()[patchI];
        if (!patch.size() || patch.coupled() || isA<wallPolyPatch>(patch)
            || isA<emptyPolyPatch>(patch) || isA<wedgePolyPatch>(patch)
            || isA<symmetryPolyPatch>(patch) || isA<symmetryPlanePolyPatch>(patch))
            continue;
        patches.push_back(patchI);
        count+=patch.size();
    }
    if (count>std::numeric_limits<int>::max())
        FatalErrorInFunction<<"Too many boundary sources for the GPU C ABI "<<count<<exit(FatalError);

    BoundaryInjectionGeometry geometry;
    std::vector<int> cells,faces,functions;
    std::vector<double> px,py,pz,ux,uy,uz,temperature,thetaValues,rates;
    cells.reserve(count);
    faces.reserve(count);
    geometry.offsets.reserve(count+1);
    for (auto* column : {&px,&py,&pz,&ux,&uy,&uz,&temperature,&thetaValues,&rates})
        column->reserve(count);

    const scalar T=valid(injectionTp) && injectionTp>SMALL ? injectionTp : TpMin;
    const scalar sourceT=max(T,max(TpMin,SMALL));
    const vectorField& centres=mesh.faceCentres();
    const vectorField& areas=mesh.faceAreas();
    const scalarField& magAreas=mesh.magFaceAreas();
    const scalarField& volumes=mesh.V();
    const vectorField& cellCentres=mesh.C().primitiveField();
    const auto& thetaCells=theta.primitiveField();
    for (const label patchI : patches)
    {
        const auto& owners=mesh.boundary()[patchI].faceCells();
        const label start=mesh.boundaryMesh()[patchI].start();
        const auto& epsPatch=epsS.boundaryField()[patchI];
        const auto& UPatch=U.boundaryField()[patchI];
        const auto& thetaPatch=theta.boundaryField()[patchI];
        const bool fixed=thetaPatch.fixesValue() && thetaPatch.size()==epsPatch.size();
        const bool extrapolate=thetaPatch.type()=="zeroGradient";
        forAll(owners,i)
        {
            const label cellI=owners[i],faceI=start+i;
            if (cellI<0 || cellI>=mesh.nCells()) continue;
            const vector u=velocity.select(UPatch[i]);
            const vector& Sf=areas[faceI];
            const scalar flux=max(epsPatch[i],scalar(0))*rhoSolid*(u & Sf);
            const vector n=Sf/(magAreas[faceI]+SMALL);
            const scalar h=Foam::pow(max(volumes[cellI],SMALL),scalar(1.0/3.0));
            const vector& centre=centres[faceI];
            vector x=centre-n*(scalar(1.e-6)*h);
            if (((x-centre) & (cellCentres[cellI]-centre))<scalar(0))
                x=centre+n*(scalar(1.e-6)*h);

            scalar value=scalar(-1);
            if (!extrapolate)
            {
                value=fixed ? thetaPatch[i] : thetaCells[cellI];
                if (!valid(value) || value<scalar(0)) value=scalar(0);
            }
            geometry.append(mesh,faceI);
            cells.push_back(int(cellI));
            faces.push_back(int(faceI));
            px.push_back(x.x()); py.push_back(x.y()); pz.push_back(x.z());
            ux.push_back(u.x()); uy.push_back(u.y()); uz.push_back(u.z());
            temperature.push_back(sourceT);
            thetaValues.push_back(value);
            thetaProgram.appendSource(functions,patchI);
            rates.push_back(max(-flux,scalar(0)));
        }
    }
    check(upload(owner,int(cells.size()),cells.data(),faces.data(),
        px.data(),py.data(),pz.data(),ux.data(),uy.data(),uz.data(),
        temperature.data(),thetaValues.data(),rates.data(),
        functions.empty()?nullptr:functions.data(),options...),
        "upload GPU resident boundary particle sources");
    check(geometry.upload(owner),"upload boundary injection polygons");
}
}

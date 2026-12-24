#pragma once
#include "gasBoundary/FoamInletValidation.H"
#include <fstream>

namespace ugkp { namespace steady {

inline void rejectInventory(const Foam::fileName& path)
{
    FatalErrorInFunction
        << "gasUGKPSteady is gas-only. Nonzero or unreadable particle inventory in "
        << path << ". Use gasUGKP for particle transport." << Foam::exit(Foam::FatalError);
}

// Velocities, temperatures, diameters and parcel weights alone do not
// represent a population. A conservative inventory does, even if epsilonS
// is absent from a converted restart.
template<class Field>
inline void checkInventoryField(const Foam::Time& time, const Foam::fvMesh& mesh,
    const Foam::word& name)
{
    using namespace Foam;
    IOobject io(name,time.timeName(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE,false);
    if (!isFile(io.objectPath(false))) return;
    const Field inventory(io,mesh);
    for (const auto& q : inventory.primitiveField())
        for (direction i=0; i<pTraits<typename Field::value_type>::nComponents; ++i)
            if (Foam::component(q,i)!=0) rejectInventory(io.objectPath(false));
}

inline void validateGasOnly(const Foam::Time& time, const Foam::fvMesh& mesh)
{
    using namespace Foam;
    IOobject eps("epsilonS",time.timeName(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE,false);
    if (isFile(eps.objectPath(false)))
        boundary::foam::validateZeroParticleFraction(volScalarField(eps,mesh),true);

    // Inspect metadata only. Never instantiate a parcel store or a sampling
    // clock in this application.
    const fileName particles=time.timePath()/"gpuResidentStrictParticles.dat";
    if (isFile(particles)) {
        std::ifstream in(particles.c_str(),std::ios::binary);
        std::string precision;
        long long count=0,chunk=0;
        if (!(in>>precision>>count>>chunk) || count!=0 || chunk<=0
            || (precision!="FP32" && precision!="FP64")) rejectInventory(particles);
    }
    const fileName source=time.timePath()/"gpuResidentStrictSourceResidual.dat";
    if (isFile(source)) {
        std::ifstream in(source.c_str());
        label faces=0,face=0;
        scalar residual=0;
        if (!(in>>faces) || faces<0 || faces>mesh.nFaces()) rejectInventory(source);
        for (label i=0;i<faces;++i)
            if (!(in>>face>>residual) || face<0 || face>=mesh.nFaces() || residual!=0)
                rejectInventory(source);
    }
    const fileName previous=time.timePath()/"gpuResidentStrictEpsGPrev.dat";
    if (isFile(previous)) {
        std::ifstream in(previous.c_str());
        label cells=0;
        scalar opening=0;
        if (!(in>>cells) || cells!=mesh.nCells()) rejectInventory(previous);
        for (label i=0;i<cells;++i)
            if (!(in>>opening) || opening!=1) rejectInventory(previous);
    }
    checkInventoryField<volVectorField>(time,mesh,"rhoUs");
    for (const char* name : {"rhoEs","rhoDs","rhoHp"})
        checkInventoryField<volScalarField>(time,mesh,name);
}

}} // namespace ugkp::steady

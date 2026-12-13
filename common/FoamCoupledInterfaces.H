#pragma once
#include "fvMesh.H"
#include "wallPolyPatch.H"
#include "PtrList.H"
#include "dictionary.H"

namespace Foam { namespace gpuThermal {

struct SolidPatchPair
{
    word fluidPatch;
    word solidPatch;
};

struct CoupledInterfaces
{
    List<SolidPatchPair> pairs;
    labelList fluidPatchIds;

    enum class Side { fluid, solid, auxiliarySolid };

    labelList patchIds(const fvMesh& mesh, const Side side) const
    {
        const auto& boundary = mesh.boundaryMesh();
        labelList ids(pairs.size());
        boolList used(boundary.size(), false);
        forAll(pairs, i)
        {
            const word& name = side == Side::solid ? pairs[i].solidPatch : pairs[i].fluidPatch;
            const label id = boundary.findPatchID(name);
            if (id < 0 || used[id])
            {
                FatalErrorInFunction << (id < 0 ? "Missing" : "Duplicate")
                    << " interface patch " << mesh.name() << '/' << name << exit(FatalError);
            }
            const polyPatch& patch = boundary[id];
            const bool fluid = side == Side::fluid;
            if (patch.empty() || patch.coupled()
             || (!isA<wallPolyPatch>(patch) && (fluid || patch.type() != polyPatch::typeName)))
            {
                FatalErrorInFunction << "Invalid interface patch " << mesh.name() << '/' << name
                    << " (" << patch.type() << ", " << patch.size() << " faces). Expected a nonempty "
                    << (fluid ? "fluid wall" : "solid wall or patch") << exit(FatalError);
            }
            ids[i] = id;
            used[id] = true;
        }
        return ids;
    }
};

inline CoupledInterfaces readCoupledInterfaces(const dictionary& coupling, const fvMesh& fluid)
{
    const bool multi = coupling.found("solidSolidInterfaces", false, false);
    const word key(multi ? "fluidSolidInterfaces" : "coupledInterfaces");
    if (!coupling.found(key, false, false)
     || coupling.found(multi ? "coupledInterfaces" : "fluidSolidInterfaces", false, false))
    {
        FatalIOErrorInFunction(coupling)
            << "Specify gas-solid patch pairs only in solidThermalCoupling." << key
            << exit(FatalIOError);
    }
    if (coupling.found("fluidPatch", false, false) || coupling.found("solidPatch", false, false))
    {
        WarningInFunction << "Ignoring obsolete top-level fluidPatch/solidPatch. Remove them and use "
            << key << " only." << nl;
    }
    const PtrList<dictionary> entries(coupling.lookup(key, false, false));
    if (entries.empty())
    {
        FatalIOErrorInFunction(coupling) << key << " must contain at least one pair" << exit(FatalIOError);
    }
    const word primary = multi ? coupling.lookup<word>("primarySolidRegion", false, false) : word();
    CoupledInterfaces result;
    result.pairs.setSize(entries.size());
    forAll(entries, i)
    {
        const dictionary& entry = entries[i];
        if (multi && (entry.lookup<word>("solidRegion", false, false) != primary
                   || entry.lookup<word>("mapping", false, false) != "conservativeNonConformal"))
        {
            FatalIOErrorInFunction(entry)
                << "Fluid-solid interface must target the primary solid with conservativeNonConformal mapping"
                << exit(FatalIOError);
        }
        result.pairs[i].fluidPatch = entry.lookup<word>("fluidPatch", false, false);
        result.pairs[i].solidPatch = entry.lookup<word>("solidPatch", false, false);
    }
    result.fluidPatchIds = result.patchIds(fluid, CoupledInterfaces::Side::fluid);
    return result;
}

}}

#pragma once
#include "fvCFD.H"
#include "inletOutletFvPatchField.H"

namespace ugkp { namespace boundary { namespace foam {

struct SstPatch
{
    int mode;
    const Foam::scalarField& values;
};

inline SstPatch sstPatch(const Foam::fvPatchScalarField& field)
{
    using Mixed=Foam::inletOutletFvPatchField<Foam::scalar>;
    if (Foam::isA<Mixed>(field))
        return {2,Foam::refCast<const Mixed>(field).refValue()};
    return {field.fixesValue()?1:0,field};
}

}}}

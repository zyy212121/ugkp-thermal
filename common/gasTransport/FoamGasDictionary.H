#pragma once
#include "fvCFD.H"

namespace Foam {

inline IOobject gasDictionarySource(const word& name,const Time& time,const fvMesh& mesh)
{
    IOobject region(name,time.constant(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE,false);
    if(isFile(region.objectPath(false)))return region;
    return IOobject(name,time.constant(),time,IOobject::MUST_READ,IOobject::NO_WRITE,false);
}

}

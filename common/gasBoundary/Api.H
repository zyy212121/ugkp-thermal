#pragma once
#include "Definition.H"
extern "C" int ugkwpGpuResidentStrictConfigureBoundary
(
    void*,int,const ugkp::boundary::Face*,int,const ugkp::boundary::Function*,
    int,const ugkp::boundary::Term*
);

// Host and device backends share this versioned source definition. The old
// array API remains available to clients with flat boundary data.
extern "C" int ugkwpGpuResidentStrictConfigureBoundaryProgram
(
    void*,const ugkp::boundary::Definition*
);

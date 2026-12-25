#pragma once
#include "SstModel.H"

namespace ugkwp {

struct SstConfiguration
{
    SstModelInput<double> model;
    double kMin,omegaMin;
    int wallTreatment;
    double wallKappa,wallE,wallCmu;
    const double *k,*omega,*wallDistance;
    const int *boundaryKMode,*boundaryOmegaMode;
    const double *boundaryK,*boundaryOmega;
    const int *boundaryTreatment,*wallOwnerFace;
};

}

extern "C" int ugkwpGpuResidentStrictConfigureSst(void*,const ugkwp::SstConfiguration*);

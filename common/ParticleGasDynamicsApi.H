#pragma once
#include "operators/ParticleExchangeModel.H"
#include "ParticleEddyHistory.H"

namespace ugkp::exchange { enum class EddyTransfer { download, restore, initialize }; }

extern "C" int ugkwpGpuResidentStrictConfigureParticleGasDynamics
(
    void* handle, const ugkp::exchange::Dynamics* controls, int* source, int* eddySources
);

extern "C" int ugkwpGpuResidentStrictParticleEddyHistory
(
    void* handle, int count, int sources, double* clocks, unsigned long long* serials,
    ugkp::exchange::EddyTransfer transfer
);

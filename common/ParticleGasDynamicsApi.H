#pragma once
#include "operators/ParticleExchangeModel.H"
#include "ParticleSamplingHistory.H"

namespace ugkp::exchange { enum class SamplingTransfer { download, restore, initialize }; }

extern "C" int ugkwpGpuResidentStrictConfigureParticleGasDynamics
(
    void* handle, const ugkp::exchange::Dynamics* controls, int* source, int* historySources
);

extern "C" int ugkwpGpuResidentStrictParticleSamplingHistory
(
    void* handle, int count, int sources, double* clocks, unsigned long long* serials,
    ugkp::exchange::SamplingTransfer transfer
);

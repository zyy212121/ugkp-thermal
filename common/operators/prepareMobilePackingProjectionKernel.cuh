#pragma once
#include "ParticleResidentInterval.H"

__global__ void prepareMobilePackingProjectionKernel
(
    DeviceState* sp,
    const GPU_OPERATOR_TIME requestedDt
)
{
    const auto dt=ugkwp::particleResidentStepDt(*sp,requestedDt);
    DeviceState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }

    // The tracker publishes whole parcels to cells. Use its free-flight mass
    // and the immobile mass for the pressure right-hand side.
    const GPU_OPERATOR_REAL epsPred =
        (s.mobilePackingPredictedMass[c]/s.V[c] + s.packingStuckRho[c])/s.rhoSolid;
    const GPU_OPERATOR_REAL signedSlack = epsPred - s.packingFraction;
    s.pressureDeltaEnergy[c] = clampRange
    (
        finiteOr
        (
            s.rhoSolid*s.V[c]*signedSlack/(dt*dt),
            GPU_OPERATOR_R(0.0)
        ),
        -OfGreat,
        OfGreat
    );
    if (signedSlack > GPU_OPERATOR_R(0.0))
    {
        seedMobilePackingActivity(s, c);
    }
}

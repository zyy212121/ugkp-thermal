#pragma once
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"
#include "PackingCapacityResidual.H"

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

    const GPU_OPERATOR_REAL invV = GPU_OPERATOR_R(1.0)/clampMin(s.V[c], OfVSmall);

    // The tracker publishes whole parcels to cells. Use its free-flight mass
    // and the immobile mass for the pressure right-hand side.
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    const bool exact=packingMassGridExact(s.reception.massGridLow,s.reception.massGridHigh,n);
    if constexpr (sizeof(GPU_OPERATOR_REAL)==sizeof(float))
    {
        const int low=s.reception.massGridLow;
        if (exact && low>=-126 && !packingMassGridExact<GPU_OPERATOR_REAL>(low,s.reception.massGridHigh,n))
        {
            auto& bed=s.reception.bed[c];
            s.mobilePackingRho[c]=GPU_OPERATOR_REAL(bed.mobile);
            s.packingStuckRho[c]=GPU_OPERATOR_REAL(bed.fixed);
            bed.mobile=bed.fixed=0;
        }
    }
    s.mobilePackingRho[c] *= invV;
    s.packingStuckRho[c] *= invV;
    if (c==0) s.reception.exactFlightMassReady=s.reception.freeFlightsReady && exact;
    if (exact)
    {
        bool excess=false;
        const double massResidual=packingCapacityResidual(s.reception.mass[c],
            s.rhoSolid,s.V[c],s.packingFraction,excess);
        s.pressureDeltaEnergy[c]=clampRange(finiteOr(massResidual/(dt*dt),
            GPU_OPERATOR_R(0.0)),-OfGreat,OfGreat);
        if (excess || !(s.reception.mass[c]<=packingMassLimit(s,c)))
            atomicExch(&s.reception.flightInventoryRequired,1);
        if (excess) seedMobilePackingActivity(s,c);
        return;
    }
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

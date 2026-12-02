#pragma once
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"

template<bool SommerfeldEnabled, bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&, int, GPU_OPERATOR_TIME);

__global__ void accumulateMobilePackingMomentsKernel(DeviceState* sp, const GPU_OPERATOR_TIME requestedDt,
    int* const mobileCountsForUnsortedDirectory)
{
    DeviceState& s = *sp;
    const auto dt = ugkwp::particleResidentStepDt(s, requestedDt);
    const int nParticles =
        clampRange(*s.particleCountDevice, 0, s.particleCapacity);
    const int low=s.reception.massGridLow, high=s.reception.massGridHigh;
    const bool exact=packingMassGridExact(low,high,nParticles);
    const bool exactNative=packingMassGridExact<GPU_OPERATOR_REAL>(low,high,nParticles);
    for
    (
        int i = blockIdx.x*blockDim.x + threadIdx.x;
        i < nParticles;
        i += blockDim.x*gridDim.x
    )
    {
        if (s.pStatus[i] != 1)
        {
            continue;
        }
        const int c = s.pCellId[i];
        if (c < 0 || c >= s.nCells)
        {
            continue;
        }
        const GPU_OPERATOR_REAL raw=s.pm[i];
        GPU_OPERATOR_REAL m;
        if constexpr (sizeof(GPU_OPERATOR_REAL)==sizeof(float))
            m=__float_as_uint(raw)<0x7f800000u ? raw : GPU_OPERATOR_R(0);
        else
            m=clampMin(finiteOr(raw,GPU_OPERATOR_R(0)),GPU_OPERATOR_R(0));
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i] != 0)
        {
            if (s.reception.next) s.reception.next[i]=c;
            if (exact) addCertifiedPackingMass(s.reception.mass,c,m,low);
            if (exactNative) addCertifiedPackingMass(s.packingStuckRho,c,m,low);
            else addPackingMass(s.packingStuckRho+c,m,low);
            continue;
        }
#endif
        if (exactNative) addCertifiedPackingMass(s.mobilePackingRho,c,m,low);
        else addPackingMass(s.mobilePackingRho+c,m,low);
        if (mobileCountsForUnsortedDirectory) atomicAdd(&mobileCountsForUnsortedDirectory[c], 1);
        const int flight = trackOneParticleLocalFaceWalk<false, true>(s, i, dt);
        if (s.reception.next) s.reception.next[i]=flight;
        const int destination = flight == ugkp::PackingReception::insideDonor ? c : flight;
        if (destination >= 0)
        {
            if (exact) addCertifiedPackingMass(s.reception.mass,destination,m,low);
            else addPackingMass(s.mobilePackingPredictedMass+destination,m,low);
        }
    }
}

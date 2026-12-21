#pragma once

inline int allocateMobileExchangeScratch(DeviceState* s)
{
    auto& k=s->particleDynamics;
    if (k.exchangeScratch || !s->particleCapacity) return 0;
    const auto slots=k.exchangeFields*std::size_t(s->particleCapacity);
    return allocate(k.exchangeScratch,slots,"cudaMalloc mobile exchange responses");
}

inline int allocateParticleGasSnapshot(DeviceState* s)
{
    const auto nc=std::size_t(s->nCells);
    int rc=allocate(s->couplingPrimitive,nc,"cudaMalloc particle coupling primitives");
    if (s->particleCapacity>0 && s->solveParticleTemperature && s->particleGasHeatTransferModelId)
    {
        auto& totals=s->particleDynamics.heatLimitTotals;
        const ParticleGasDynamicsState::HeatLimitTotals zero{};
        if (allocate(totals,1,"cudaMalloc particle heat limit totals")
            || copyToDevice(totals,&zero,1,"clear particle heat limit totals"))
        {
            release(totals);
            return 1;
        }
    }
    rc|=allocate(s->couplingTransport,nc,"cudaMalloc particle coupling transport");
    if (s->particleCapacity>0 && s->nCellPlanes>0 && s->dragModelId!=ugkp::exchange::none)
    {
        rc|=allocate(s->particleDynamics.flightPlanes,std::size_t(s->nCellPlanes),"cudaMalloc particle flight planes");
        rc|=allocateMobileExchangeScratch(s);
    }
    return rc;
}

inline void releaseParticleGasExchange(DeviceState* s)
{
    if (auto& totals=s->particleDynamics.heatLimitTotals)
    {
        ParticleGasDynamicsState::HeatLimitTotals value{};
        if (cudaMemcpy(&value,totals,sizeof(value),cudaMemcpyDeviceToHost)==cudaSuccess && value.cellSteps)
            std::fprintf(stderr,"PARTICLE_GAS_HEAT_LIMIT cell_steps=%llu deferred_request_J=%.12g\n",
                value.cellSteps,value.deferredRequest);
        release(totals);
    }
    release(s->particleExchange);
    release(s->particleExchangeEnergy);
    release(s->couplingPrimitive);
    release(s->couplingTransport);
    release(s->particleDynamics.wallPlanes);
    release(s->particleDynamics.faceProfile);
    release(s->particleDynamics.flightPlanes);
    release(s->particleDynamics.exchangeScratch);
    release(s->particleDynamics.eddyClock);
    release(s->particleDynamics.eddySample);
    release(s->particleDynamics.spin);
    release(s->particleDynamics.cellEddy);
    release(s->particleDynamics.compactEddyClock);
    release(s->particleDynamics.eddySerial);
}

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

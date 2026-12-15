#pragma once

inline void releaseParticleGasExchange(DeviceState* s)
{
    release(s->particleExchange);
    release(s->particleExchangeEnergy);
    release(s->couplingPrimitive);
    release(s->couplingTransport);
    release(s->particleDynamics.wallPlanes);
    release(s->particleDynamics.faceProfile);
    release(s->particleDynamics.exchangeScratch);
    release(s->particleDynamics.eddyClock);
    release(s->particleDynamics.eddySample);
    release(s->particleDynamics.spin);
    release(s->particleDynamics.cellEddy);
    release(s->particleDynamics.compactEddyClock);
    release(s->particleDynamics.eddySerial);
}

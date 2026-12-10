#pragma once

struct ParticleExternalAcceleration
{
    GpuReal x,y,z;
};

template<class State>
__device__ __forceinline__ ParticleExternalAcceleration particleExternalAcceleration(const State& s,int c)
{
    return {s.gravityX-s.gradPx[c]*s.invRhoSolid,
            s.gravityY-s.gradPy[c]*s.invRhoSolid,
            s.gravityZ-s.gradPz[c]*s.invRhoSolid};
}

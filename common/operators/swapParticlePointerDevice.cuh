#pragma once

template<class T>
__host__ __device__ __forceinline__ void swapParticlePointerDevice(T*& active, T*& scratch)
{
    T* const oldActive = active;
    active = scratch;
    scratch = oldActive;
}

template<class State>
__host__ __device__ __forceinline__ void swapParticleVelocityLevels(State& s)
{
    swapParticlePointerDevice(s.pux,s.puxOld);
    swapParticlePointerDevice(s.puy,s.puyOld);
    swapParticlePointerDevice(s.puz,s.puzOld);
}

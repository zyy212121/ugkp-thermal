#pragma once

__device__ unsigned long long mixSeed(unsigned long long x)
{
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

__device__ GPU_OPERATOR_REAL uniform01Device(unsigned long long& state)
{
    state = mixSeed(state + 0x9e3779b97f4a7c15ULL);
    return static_cast<GPU_OPERATOR_REAL>(state >> 11)*GPU_OPERATOR_R(0x1p-53);
}

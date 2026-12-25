#pragma once

#include "../ParticleSampling.H"

__device__ __forceinline__ double particleDispersionUnit(const unsigned long long z)
{
    return (double((z >> 11) + 1ULL))*(1.0/9007199254740993.0);
}

struct ParticleEddySample
{
    GpuReal x, y, z;
};

__device__ __forceinline__ ParticleEddySample generateParticleEddy(unsigned long long tag)
{
    const unsigned long long key = ugkwp::particleSequenceMix(tag);
    const double u1 = particleDispersionUnit(ugkwp::particleSequenceMix(key ^ 0x1ULL));
    const double u2 = particleDispersionUnit(ugkwp::particleSequenceMix(key ^ 0x2ULL));
    const double u3 = particleDispersionUnit(ugkwp::particleSequenceMix(key ^ 0x3ULL));
    const double u4 = particleDispersionUnit(ugkwp::particleSequenceMix(key ^ 0x4ULL));
    const double r1 = sqrt(-2.0*log(u1)), r2 = sqrt(-2.0*log(u3));
    const double twoPi = 6.283185307179586;
    const double c1 = cos(twoPi*u2), s1 = sin(twoPi*u2), c2 = cos(twoPi*u4);
    const ParticleEddySample sample{GpuReal(r1*c1),GpuReal(r1*s1),GpuReal(r2*c2)};
    return sample;
}

__device__ __forceinline__ GpuReal eddyValidBefore(double turn,double phase)
{
    if (!(turn>=0 && turn<0x1p52)) return GpuReal(0);
    const double below=__longlong_as_double(__double_as_longlong(turn+1.0)-1);
    const double limit=__dsub_rd(below,phase);
    if constexpr (sizeof(GpuReal)==sizeof(float)) return __double2float_rd(limit);
    return GpuReal(limit);
}

__device__ __forceinline__ ParticleEddySample particleEddySample
(
    GpuReal* slot,size_t stride,double clock,const unsigned long long* identity,
    unsigned long long seed
)
{
    if (clock>=0.0 && clock<__ldcs(slot))
        return {__ldcs(slot+stride),__ldcs(slot+2*stride),__ldcs(slot+3*stride)};
    const auto id=__ldcs(identity)^ugkwp::particleSequenceMix(seed);
    const double phase=particleDispersionUnit(ugkwp::particleSequenceMix(id^0x6a09e667f3bcc909ULL));
    const double turn=floor(clock+phase);
    const auto eddy=static_cast<unsigned long long>(turn);
    const auto sample=generateParticleEddy(id^ugkwp::particleSequenceMix(eddy));
    slot[0]=eddyValidBefore(turn,phase);
    slot[stride]=sample.x;
    slot[2*stride]=sample.y;
    slot[3*stride]=sample.z;
    return sample;
}

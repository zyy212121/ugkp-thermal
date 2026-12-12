#pragma once

__device__ __forceinline__ unsigned long long particleDispersionMix(unsigned long long z)
{
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27))*0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double particleDispersionUnit(const unsigned long long z)
{
    return (double((z >> 11) + 1ULL))*(1.0/9007199254740993.0);
}

struct ParticleEddySample
{
    double radius1, cosine1, sine1, radius2, cosine2;
};

__device__ __forceinline__ ParticleEddySample particleEddySample
(
    double2* slot, const size_t stride, const unsigned long long tag
)
{
    const auto entry = slot[0];
    if (tag && static_cast<unsigned long long>(__double_as_longlong(entry.x)) == tag)
    {
        const auto first = slot[stride];
        const auto second = slot[2*stride];
        return {entry.y, first.x, first.y, second.x, second.y};
    }
    const unsigned long long key = particleDispersionMix(tag);
    const double u1 = particleDispersionUnit(particleDispersionMix(key ^ 0x1ULL));
    const double u2 = particleDispersionUnit(particleDispersionMix(key ^ 0x2ULL));
    const double u3 = particleDispersionUnit(particleDispersionMix(key ^ 0x3ULL));
    const double u4 = particleDispersionUnit(particleDispersionMix(key ^ 0x4ULL));
    const double r1 = sqrt(-2.0*log(u1)), r2 = sqrt(-2.0*log(u3));
    const double twoPi = 6.283185307179586;
    const double c1 = cos(twoPi*u2), s1 = sin(twoPi*u2), c2 = cos(twoPi*u4);
    slot[0] = make_double2(__longlong_as_double(tag), r1);
    slot[stride] = make_double2(c1, s1);
    slot[2*stride] = make_double2(r2, c2);
    return {r1, c1, s1, r2, c2};
}

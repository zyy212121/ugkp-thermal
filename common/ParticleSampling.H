#pragma once

namespace ugkwp {
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
unsigned long long particleSequenceMix(unsigned long long x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
}

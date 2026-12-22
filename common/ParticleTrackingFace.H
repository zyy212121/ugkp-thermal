#pragma once

namespace ugkp
{
namespace particleTracking
{
// Host mesh packing and device tracking share the same per-backend wire values.
struct GasFaceKinds
{
    static constexpr int periodic = 5;
};

struct ThermalFaceKinds
{
    static constexpr int escape = 4;
    static constexpr int contact = 5;
    static constexpr int periodic = 6;
};

// Tracking-plane coordinates use binary64 in both field precisions.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline double periodicCoordinate(double hit, double shift, double epsilon, double normal)
{
    return (hit - shift) + epsilon*normal;
}

#if defined(__CUDACC__)
__host__ __device__
#endif
inline double reflectedCoordinate(double hit, double epsilon, double normal)
{
    return hit - epsilon*normal;
}
}
}

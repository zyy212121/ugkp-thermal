#pragma once
#include "ParticleInteriorBounds.H"
#include <cmath>
#include <limits>
#include <cuda_runtime.h>

namespace ugkp { namespace packingPreview {
using Plane = float4;
using Box = particleTracking::InteriorBounds;

__host__ __device__ inline Plane* records(Box* boxes, int cells)
{
    static_assert(sizeof(Box) % alignof(Plane) == 0);
    return reinterpret_cast<Plane*>(boxes + cells);
}

__host__ __device__ inline const Plane* records(const Box* boxes, int cells)
{
    return reinterpret_cast<const Plane*>(boxes + cells);
}

inline Plane inwardPlane(double a, double b, double c, double d, Plane extent)
{
    constexpr float inf = std::numeric_limits<float>::infinity();
    if (!(std::fabs(a) <= 0x1p16 && std::fabs(b) <= 0x1p16 &&
          std::fabs(c) <= 0x1p16 && std::fabs(d) <= 0x1p64))
        return {0.f, 0.f, 0.f, -inf};

    const double mag = std::fabs(a)*extent.x + std::fabs(b)*extent.y + std::fabs(c)*extent.z;
    const double guard = 0x1p-21*mag + 0x1p-84 + 0x1p-50*std::fabs(d);
    float threshold = std::nextafter(float(d - guard), -inf);
    if (std::fabs(threshold) < std::numeric_limits<float>::min())
        threshold = -std::numeric_limits<float>::min();
    return {float(a), float(b), float(c), threshold};
}

template<class Geometry>
inline bool build(Plane* out, const Geometry& g, int cells, int count)
{
    double bx = 0, by = 0, bz = 0;
    for (int c = 0; c < cells; ++c)
    {
        const double pad = 4.0*g.cellLength[c];
        if (!(pad > 0) || !std::isfinite(pad) || !std::isfinite(g.Cx[c])
            || !std::isfinite(g.Cy[c]) || !std::isfinite(g.Cz[c])) return false;
        bx = std::fmax(bx, std::fabs(g.Cx[c]) + pad);
        by = std::fmax(by, std::fabs(g.Cy[c]) + pad);
        bz = std::fmax(bz, std::fabs(g.Cz[c]) + pad);
    }
    if (!(bx < 0x1p31 && by < 0x1p31 && bz < 0x1p31)) return false;
    const auto bound = [](double m) {
        return std::nextafter(float(std::fmax(m, 0x1p-32)), std::numeric_limits<float>::infinity());
    };
    out[0] = {bound(bx), bound(by), bound(bz), 0.f};
    for (int c = 0; c < cells; ++c)
    {
        const int start = g.cellPlaneStart[c], n = g.cellPlaneCount[c];
        if (n <= 0) continue;
        if (start < 0 || start > count || n > count - start) return false;
        for (int p = start; p < start + n; ++p)
            out[1 + size_t(p)] = inwardPlane(g.planeNx[p], g.planeNy[p], g.planeNz[p], g.planeD[p], out[0]);
    }
    return true;
}
}}

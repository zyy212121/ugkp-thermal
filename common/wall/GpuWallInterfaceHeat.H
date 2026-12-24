#include "GpuPrecisionTypes.H"
#ifndef GPU_THERMAL_GPU_WALL_INTERFACE_HEAT_H
#define GPU_THERMAL_GPU_WALL_INTERFACE_HEAT_H

#include <cmath>
#include <limits>
#include <cfloat>

#if defined(__CUDACC__)
#define GPU_WALL_INTERFACE_HD __host__ __device__
#else
#define GPU_WALL_INTERFACE_HD
#endif

namespace Foam
{
namespace gpuThermal
{
constexpr GpuReal wallInterfacePi =
    GPU_R(3.141592653589793238462643383279502884);

template<class Real>
GPU_WALL_INTERFACE_HD inline bool finiteWallInterfaceValue(const Real value) noexcept
{
    return value == value && value >= -std::numeric_limits<Real>::max()
        && value <= std::numeric_limits<Real>::max();
}

GPU_WALL_INTERFACE_HD inline GpuReal wallInterfaceLog1pMinusX
(
    const GpuReal x
) noexcept
{
    // log1p(x)-x loses the entire leading term for a short heat interval.
    // Use the same atanh expansion for both wall response models.
    if (std::fabs(x) < (sizeof(GpuReal)==4 ? GPU_R(.25) : GPU_R(.015625)))
    {
        const GpuReal z=x/(GPU_R(2)+x), z2=z*z;
        return z*(GPU_R(2)*z2*(GPU_R(1./3)+z2*(GPU_R(.2)
             + z2*(GPU_R(1./7)+z2*GPU_R(1./9))))-x);
    }
    return std::log1p(x)-x;
}

GPU_WALL_INTERFACE_HD inline GpuReal wallInterfaceResistanceTimeIntegral
(
    const GpuTime age0S,
    const GpuTime age1S,
    const GpuReal baseResistanceM2KW,
    const GpuReal wallEffusivityWsHalfM2K,
    const bool wallTransientResistance
) noexcept
{
    const GpuTime deltaAge = age1S - age0S;
    if (deltaAge == GPU_R(0.0))
    {
        return GPU_R(0.0);
    }
    if (!wallTransientResistance)
    {
        return GpuReal(deltaAge)/baseResistanceM2KW;
    }
    const GpuReal c = std::sqrt(wallInterfacePi)/wallEffusivityWsHalfM2K;
    const GpuTime root0 = std::sqrt(age0S);
    const GpuTime root1 = std::sqrt(age1S);
    const GpuTime rootDifference = deltaAge/(root1+root0);

    if (baseResistanceM2KW == GPU_R(0.0))
    {
        const GpuReal integral = GPU_R(2.0)*GpuReal(rootDifference)/c;
        return integral;
    }
    const GpuReal x0 = c*GpuReal(root0);
    const GpuReal dx = c*GpuReal(rootDifference);
    const GpuReal denominator0 = baseResistanceM2KW + x0;
    const GpuReal ratioIncrement = dx/denominator0;
    const GpuReal bracket =
        x0*ratioIncrement
      - baseResistanceM2KW*wallInterfaceLog1pMinusX(ratioIncrement);
    const GpuReal integral = GPU_R(2.0)*bracket/(c*c);
    return integral;
}

GPU_WALL_INTERFACE_HD inline GpuReal wallInterfaceConductanceTimeIntegral
(
    const GpuReal areaM2,
    const GpuReal contactAreaScale,
    const GpuTime age0S,
    const GpuTime age1S,
    const GpuReal interfaceResistanceM2KW,
    const GpuReal particleAdditionalResistanceM2KW,
    const GpuReal wallEffusivityWsHalfM2K,
    const bool wallTransientResistance
) noexcept
{
    if (areaM2 == GPU_R(0.0))
    {
        return GPU_R(0.0);
    }
    const GpuReal resistanceIntegral = wallInterfaceResistanceTimeIntegral
    (
        age0S,
        age1S,
        interfaceResistanceM2KW + particleAdditionalResistanceM2KW,
        wallEffusivityWsHalfM2K,
        wallTransientResistance
    );
    const GpuReal conductanceIntegral =
        contactAreaScale*areaM2*resistanceIntegral;
    return conductanceIntegral;
}

}
}

#undef GPU_WALL_INTERFACE_HD

#endif

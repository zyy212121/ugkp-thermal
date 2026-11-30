#pragma once
#include <type_traits>
#include <cmath>
#include <limits>
#include "../gpu/CompensatedArithmetic.H"
#include <utility>
#include "GasModel.H"

namespace ugkwp
{


template<class State>
using GasEnergyScalar = typename std::remove_cv<typename std::remove_reference
<decltype(std::declval<State>().rhoE[0])>::type>::type;

template<class Energy>
UGKWP_GAS_HD inline bool gasEnergyFinite(Energy value) noexcept
{
    return std::isfinite(value);
}



template<class Energy>
UGKWP_GAS_HD inline bool gasEnergyFallbackFinite(Energy value) noexcept
{


    if constexpr (std::is_same<Energy,float>::value) return std::isfinite(value);
    else return value == value && value < 1.0e300 && value > -1.0e300;
}

template<class Energy>
UGKWP_GAS_HD inline Energy gasEnergyFiniteOr(Energy value, Energy fallback) noexcept
{ return gasEnergyFallbackFinite(value) ? value : fallback; }

template<class Energy>
UGKWP_GAS_HD inline Energy gasEnergyClampMin(Energy value, Energy minimum) noexcept
{ return value < minimum ? minimum : value; }


template<class Energy>
UGKWP_GAS_HD inline Energy gasLegacyCaloricDenominator
(Energy gamma, Energy small) noexcept
{ return gasEnergyClampMin(gamma-Energy(1),small); }

template<class Energy>
UGKWP_GAS_HD inline Energy gasLegacyThermalMinimumInternalEnergy
(Energy density, Energy gasConstant, Energy temperatureMin,
 Energy gamma, Energy small) noexcept
{
    return density*gasConstant*temperatureMin/gasLegacyCaloricDenominator(gamma,small);
}

template<class Energy>
UGKWP_GAS_HD inline Energy gasLegacyMinimumInternalEnergy
(Energy rhoMin, Energy density, Energy gasConstant, Energy temperatureMin,
 Energy gamma, Energy small) noexcept
{
    return gasEnergyClampMin(rhoMin, gasLegacyThermalMinimumInternalEnergy
        (density,gasConstant,temperatureMin,gamma,small));
}

// The two representations have different native evaluation orders. In extreme
// ranges, carry the common binary exponent outside the squared norm.
enum class KineticCoordinates { velocity, momentum };

template<KineticCoordinates Coordinates, class Energy>
UGKWP_GAS_HD inline Energy gasKineticEnergy
(Energy density, Energy x, Energy y, Energy z) noexcept
{
    constexpr bool momentum = Coordinates == KineticCoordinates::momentum;
    const Energy high = std::ldexp(Energy(1), (std::numeric_limits<Energy>::max_exponent-1)/3);
    const Energy low = Energy(1)/high;
    const Energy largest = std::fmax(std::fabs(x),std::fmax(std::fabs(y),std::fabs(z)));
    const Energy densityMagnitude = std::fabs(density);
    if ((largest >= low && largest <= high && densityMagnitude >= low && densityMagnitude <= high)
        || largest == Energy(0) || (momentum && density == Energy(0))
        || !std::isfinite(largest) || !std::isfinite(density))
    {
        if constexpr (momentum)
            return Energy(0.5)*(x*x+y*y+z*z)/density;
        else
            return Energy(0.5)*density*(x*x+y*y+z*z);
    }

    int vectorExponent, densityExponent;
    std::frexp(largest,&vectorExponent);
    const Energy densityFraction = std::frexp(density,&densityExponent);
    x=std::ldexp(x,-vectorExponent);
    y=std::ldexp(y,-vectorExponent);
    z=std::ldexp(z,-vectorExponent);
    ugkp::gpu::CompensatedValue<Energy> sum{};
    sum.addProduct(x,x);
    sum.addProduct(y,y);
    sum.addProduct(z,z);
    if constexpr (momentum)
        return std::ldexp(sum.dividedBy({densityFraction,Energy(0)}).high,
                          2*vectorExponent-densityExponent-1);
    else
        return std::ldexp(std::copysign(sum.times(densityFraction).high,density),
                          2*vectorExponent+densityExponent-1);
}

template<class Energy>
UGKWP_GAS_HD inline Energy gasLegacyKineticEnergy
(Energy density, Energy ux, Energy uy, Energy uz) noexcept
{
    return gasKineticEnergy<KineticCoordinates::velocity>(density,ux,uy,uz);
}

template<class Energy>
UGKWP_GAS_HD inline Energy gasKineticEnergyFromMomentum
(Energy density, Energy mx, Energy my, Energy mz) noexcept
{
    return gasKineticEnergy<KineticCoordinates::momentum>(density,mx,my,mz);
}

}

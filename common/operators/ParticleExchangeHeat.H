#pragma once
#include <cmath>

#if defined(__CUDACC__)
#define UGKP_EXCHANGE_HEAT_HD __host__ __device__
#else
#define UGKP_EXCHANGE_HEAT_HD
#endif

namespace ugkwp
{
// Preserve weak exchanges even when 1-exp(-x) rounds to zero. Callers
// supply either their caloric tangent or their chord through a phase change.
template<class Real>
UGKP_EXCHANGE_HEAT_HD inline Real thermalRelaxationFraction(Real x)
{
    return -std::expm1(-x);
}

template<class Real>
UGKP_EXCHANGE_HEAT_HD inline Real relaxedSpecificEnthalpy
(
    Real equilibriumDifference, Real conductanceIntegral, Real mass, Real secantCp
)
{
    return equilibriumDifference*thermalRelaxationFraction(conductanceIntegral/mass/secantCp);
}


template<class Real, class Caloric>
UGKP_EXCHANGE_HEAT_HD inline Real boundedParticleExchangeHeat
(
    const Real temperature, const Real target, const Real minimum, const Real maximum,
    const Real coefficient, const Caloric& law
)
{
    const Real end = target < minimum ? minimum : (target > maximum ? maximum : target);
    const Real delta = end - temperature;
    if (!(coefficient > Real(0)) || delta == Real(0)) return Real(0);
    const Real proposed = coefficient*delta;
    if (coefficient <= Real(law.solidCp)) return proposed;
    const Real ts = Real(law.solidus()), tl = Real(law.liquidus());
    if (temperature >= ts && temperature <= tl && end >= ts && end <= tl
        && coefficient <= Real(law.mushyCp())) return proposed;
    if (temperature >= tl && end >= tl && coefficient <= Real(law.liquidCp(tl)))
        return proposed;
    const Real limit = Real(law.enthalpyIncrement(temperature, delta));
    return delta > Real(0) ? (proposed < limit ? proposed : limit)
                           : (proposed > limit ? proposed : limit);
}

template<class Real, class Caloric>
UGKP_EXCHANGE_HEAT_HD inline Real particleExchangeHeatCoefficient
(
    const Real temperature, const Real seen, const Real minimum, const Real maximum,
    const Real conductancePerMassDt, const Caloric& law
)
{
    if (!(conductancePerMassDt > Real(0))) return Real(0);
    const Real cp = Real(law.specificHeat(temperature));
    if (!(cp > Real(0))) return Real(0);
    const Real coefficient = cp*thermalRelaxationFraction(conductancePerMassDt/cp);
    if (seen == temperature || (coefficient <= Real(law.solidCp)
        && seen >= minimum && seen <= maximum)) return coefficient;
    const Real heat = boundedParticleExchangeHeat
        (temperature, seen, minimum, maximum, coefficient, law);
    return heat/(seen - temperature);
}

}

#undef UGKP_EXCHANGE_HEAT_HD

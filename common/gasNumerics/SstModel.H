#pragma once

namespace ugkwp {

// Model constants are independent of the clock, wall closure and precision.
// Do not substitute a time-step or positivity policy for a production limit.
template<class R> struct SstDefaults
{
    static constexpr R alphaK1=R(.85), alphaK2=R(1);
    static constexpr R alphaOmega1=R(.5), alphaOmega2=R(.856);
    static constexpr R beta1=R(.075), beta2=R(.0828), betaStar=R(.09);
    static constexpr R gamma1=R(5)/R(9), gamma2=R(.44);
    static constexpr R a1=R(.31), b1=R(1), c1=R(10);
};
}

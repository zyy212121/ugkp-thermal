#pragma once

namespace ugkwp {

template<class R> struct SstDefaults
{
    static constexpr R alphaK1=R(.85), alphaK2=R(1);
    static constexpr R alphaOmega1=R(.5), alphaOmega2=R(.856);
    static constexpr R beta1=R(.075), beta2=R(.0828), betaStar=R(.09);
    static constexpr R gamma1=R(5)/R(9), gamma2=R(.44);
    static constexpr R a1=R(.31), b1=R(1), c1=R(10);
};

template<class R> struct SstModelInput
{
    using D=SstDefaults<R>;
    R sigmaK1=D::alphaK1, sigmaK2=D::alphaK2;
    R sigmaOmega1=D::alphaOmega1, sigmaOmega2=D::alphaOmega2;
    R beta1=D::beta1, beta2=D::beta2, betaStar=D::betaStar;
    R gamma1=D::gamma1, gamma2=D::gamma2;
    R a1=D::a1, b1=D::b1, productionLimit=D::c1;
};
}

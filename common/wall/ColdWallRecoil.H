#pragma once
#include "../operators/Relaxation.H"
#include <cmath>

#ifdef __CUDACC__
#define UGKP_RECOIL_HD __host__ __device__
#else
#define UGKP_RECOIL_HD
#endif

namespace Foam { namespace gpuThermal {

// A film of thickness h ~ D/beta^2 retracts at sqrt(sigma/(rho h)) ~ beta over a distance ~ beta D,
// so the capillary-inertial recoil time is a fixed multiple of t_D = sqrt(rho D^3/sigma).
// 0.68: fitted to isothermal VOF impacts (We 2-40, Re 30-400, contact angle 145 deg).
template<class Time>
UGKP_RECOIL_HD inline Time coldWallRecoilDuration
(
    const Time radialTime, const Time capillaryTime
) noexcept
{
    return std::hypot(radialTime, Time(0.68)*capillaryTime);
}

// Contact radius 1 - y^p: constant retraction speed for a thin film (p -> 1),
// start from rest for a thick drop (p -> 2); the weight beta^-3 is thickness/radius.
template<class Real>
UGKP_RECOIL_HD inline Real coldWallRecoilExponent(Real betaSquared) noexcept
{
    const Real b2 = std::fmax(betaSquared, Real(1));
    return Real(1) + Real(1)/(b2*std::sqrt(b2));
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallRecoilArea(Real phase, Real exponent) noexcept
{
    const Real radius = Real(1) - std::pow(phase, exponent);
    return radius*radius;
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallRecoilArea
(
    const Real phase, const Real maximumArea, const Real diameter
) noexcept
{
    if (!(phase > Real(0))) return Real(1);
    if (phase >= Real(1)) return Real(0);
    constexpr Real pi = Real(3.14159265358979323846);
    const Real spreadSquared = maximumArea/(Real(0.25)*pi*diameter*diameter);
    return coldWallRecoilArea(phase, coldWallRecoilExponent(spreadSquared));
}

// J = 2 integral a(s^2) ds. Spreading integrates to 14 sqrt(peak)/15.
// On recoil s = r + (1-r)x^2 regularizes the fractional power at its start.
// Use eight-point Gauss-Legendre on [0,1], with both endpoints excluded.
template<class Real>
UGKP_RECOIL_HD inline Real coldWallViscousTangentialIntegral(Real peak, Real betaSquared) noexcept
{
    const Real r = std::sqrt(peak);
    const Real exponent = coldWallRecoilExponent(betaSquared);
    const Real b = (Real(1)-r)/(Real(1)+r);
    const auto sample = [=](Real x)
    {
        const Real z = x*x;
        const Real phase = z*(Real(1)-b*(Real(1)-z));
        return x*coldWallRecoilArea(phase, exponent);
    };
    const auto pair = [=](Real x) { return sample(x) + sample(Real(1)-x); };
    const Real recoil =
        Real(0.05061426814518813)*pair(Real(0.01985507175123188))
      + Real(0.11119051722668724)*pair(Real(0.10166676129318663))
      + Real(0.15685332293894364)*pair(Real(0.23723379504183550))
      + Real(0.18134189168918099)*pair(Real(0.40828267875217510));
    return (Real(14)/Real(15))*r + Real(4)*(Real(1)-r)*recoil;
}

// The fractional tangential speed loss, 1 - exp(-K), in the moving wall frame.
template<class Real>
UGKP_RECOIL_HD inline Real coldWallViscousTangentialLoss
(
    Real peak, Real beta, Real ohnesorge, Real durationOverCapillary
) noexcept
{
    const Real b2 = beta*beta;
    const Real integral = coldWallViscousTangentialIntegral(peak,b2);
    const Real k = Real(0.84628437532163443)*std::sqrt(ohnesorge*durationOverCapillary)*b2*integral;
    return ugkwp::relaxationFraction(k);
}

template<class Real>
struct ColdWallImpulse
{
    Real x,y,z,heat;
};

// Specific impulse delivered to the wall and heat retained by the particle.
// The saved velocity has already paid the viscous loss when release is evaluated.
template<class Real>
UGKP_RECOIL_HD inline ColdWallImpulse<Real> coldWallImpulse
(
    Real u, Real v, Real w, Real nx, Real ny, Real nz, Real un,
    Real normalImpulse, Real normalHeat, Real tangentialLoss
) noexcept
{
    const Real tx=u-un*nx, ty=v-un*ny, tz=w-un*nz;
    const Real heat=Real(.5)*tangentialLoss*(Real(2)-tangentialLoss)*(tx*tx+ty*ty+tz*tz);
    return {normalImpulse*nx+tangentialLoss*tx,
            normalImpulse*ny+tangentialLoss*ty,
            normalImpulse*nz+tangentialLoss*tz, normalHeat+heat};
}

// Isothermal rebound energy fraction e_iso^2 = rebound kinetic energy / impact kinetic energy.
// Energies in units of pi sigma D^2 / 12 (Pasandideh-Fard 1996): S(beta) = 8/beta + 3 beta^2 (1 - cos) - 12,
// S_eq of the Young spherical cap; eta = Lamb-damped oscillator decay to the cap (zeta = 2.5 Oh);
// the factor 1/2 is the Culick retraction loss. E_end = S_eq + (S_max - S_eq) eta / 2, e_iso^2 = E_end / We.
// Deposition: the kinetic energy of the solidified volume fraction phi is lost (Bhola 1997), so the drop
// stays when phi >= e_iso^2 and otherwise leaves with V_out / V_in = sqrt(e_iso^2 - phi).
// The result is kept strictly positive: zero marks a contact without this model, and
// coldWallNoReboundEnergy marks a contact with no rebound energy (E_end <= 0, wetting caps).
constexpr double coldWallNoReboundEnergy = 1.0e-30;

template<class Real>
UGKP_RECOIL_HD inline Real coldWallCapEnergy(const Real c) noexcept
{
    const Real m = Real(1)-c;
    return Real(12)*(std::cbrt(Real(.25)*(Real(2)+c)*m*m)-Real(1));
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallStoredReboundEnergy
(
    const Real weber, const Real ohnesorge, const Real maximumSpread, const Real contactAngleCosine, const Real surfaceCap
) noexcept
{
    constexpr Real pi = Real(3.14159265358979323846);
    constexpr Real floor = Real(coldWallNoReboundEnergy);
    if (!(weber > Real(0)) || !(maximumSpread > Real(0))) return Real(1);
    const Real c = std::fmin(std::fmax(contactAngleCosine, Real(-1)), Real(1));
    const Real oneMinus = Real(1) - c;
    const Real surfaceMax = Real(8)/maximumSpread + Real(3)*maximumSpread*maximumSpread*oneMinus - Real(12);
    const Real zeta = Real(2.5)*ohnesorge;
    const Real decay = zeta < Real(1)
        ? std::exp(-Real(2)*zeta*(pi - std::acos(zeta))/std::sqrt(Real(1) - zeta*zeta)) : Real(0);
    const Real remaining = std::fma(Real(0.5)*decay, surfaceMax - surfaceCap, surfaceCap);
    return std::fmin(std::fmax(remaining/weber, floor), Real(1));
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallIsothermalReboundEnergy
(
    const Real weber, const Real ohnesorge, const Real maximumSpread, const Real c
) noexcept
{
    return coldWallStoredReboundEnergy(weber,ohnesorge,maximumSpread,c,coldWallCapEnergy(c));
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallImpactReboundEnergy
(
    const bool sphericalCap, const Real weber, const Real ohnesorge, const Real maximumSpread,
    const Real contactAngleCosine, const Real surfaceCap
) noexcept
{
    return sphericalCap ? Real(coldWallNoReboundEnergy)
        : coldWallStoredReboundEnergy(weber, ohnesorge, maximumSpread, contactAngleCosine, surfaceCap);
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallImpactReboundEnergy
(
    const bool sphericalCap, const Real weber, const Real ohnesorge, const Real maximumSpread,
    const Real contactAngleCosine
) noexcept
{
    return coldWallImpactReboundEnergy(sphericalCap,weber,ohnesorge,maximumSpread,contactAngleCosine,
        coldWallCapEnergy(contactAngleCosine));
}

// The contact ends in a deposit: pinned (frozen footprint), or no rebound energy is left
// (phi >= e_iso^2, or no rebound energy at impact). reboundEnergy 0 = contact without this model.
template<class Real>
UGKP_RECOIL_HD inline bool coldWallContactDeposits
(
    const Real frozenArea, const Real reboundEnergy, const Real solidFraction
) noexcept
{
    return frozenArea > Real(0)
        || (reboundEnergy > Real(0)
         && (!(reboundEnergy > Real(coldWallNoReboundEnergy)) || solidFraction >= reboundEnergy));
}

// Tangential velocity retains 1 - phi/e_iso^2. Only normal speed takes the square root.
template<class Real>
UGKP_RECOIL_HD inline Real coldWallSolidifiedTangentialFactor(Real reboundEnergy, Real solidFraction) noexcept
{
    if (!(reboundEnergy > Real(0))) return Real(1);
    return std::fmax(Real(1) - solidFraction/reboundEnergy, Real(0));
}

template<class Real>
UGKP_RECOIL_HD inline Real coldWallSolidifiedReboundFactor
(
    const Real reboundEnergy, const Real solidFraction
) noexcept
{
    return std::sqrt(coldWallSolidifiedTangentialFactor(reboundEnergy,solidFraction));
}

} }

#undef UGKP_RECOIL_HD

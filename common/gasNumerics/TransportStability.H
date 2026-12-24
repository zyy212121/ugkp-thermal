#pragma once

#include <cmath>
#include <limits>

#if defined(__CUDACC__)
# define UGKP_STABILITY_HD __host__ __device__
#else
# define UGKP_STABILITY_HD
#endif

// Shared by both precisions and by the physical and pseudo-time drivers.
// No OpenFOAM, allocation or stream dependencies belong in this file.
namespace ugkwp { namespace transport {

struct Policy
{
    double diffusionWeight = 0; // Co_target / D_target, zero = acoustic only
    bool limitSstOutflow = false;
    bool parabolicCorrection = false;

    bool operator!=(const Policy& other) const
    {
        return diffusionWeight != other.diffusionWeight
            || limitSstOutflow != other.limitSstOutflow
            || parabolicCorrection != other.parabolicCorrection;
    }
};

struct Regime
{
    bool sst, lowRe, euler, adaptive;
    int refresh;

    bool donorSupported() const { return sst && lowRe && euler; }
    bool diffusionSupported() const { return lowRe && adaptive && refresh == 1; }
    double defaultDiffusionNumber() const
    {
        // Unit forward Euler diagonal budget. Convection consumes its
        // fraction of the same budget, not a second independent maximum.
        return sst && diffusionSupported() ? 1. : 0.;
    }

    // Resolve once before graph capture. An explicit zero is the compatibility
    // opt-out. Neither the SST production coefficient nor a fixed dt is tuned.
    const char* resolve(double co, double diffusion, int donor, Policy& out) const
    {
        if (donor != 0 && donor != 1)
            return "gasTimeStep.limitSstOutflow must be 0 or 1";
        if (donor && !donorSupported())
            return "gasTimeStep.limitSstOutflow needs Euler and lowRe SST";
        if (!std::isfinite(diffusion) || diffusion < 0)
            return "gasTimeStep.maxDiffusionNumber must be finite and nonnegative";
        if (diffusion > 0 && !diffusionSupported())
            return "diffusion control needs lowRe walls, adjustTimeStep yes and courantUpdateInterval 1";
        const double weight = diffusion > 0 ? co / diffusion : 0.;
        if (diffusion > 0 && (!(weight > 0) || !std::isfinite(weight)))
            return "invalid ratio of maxCo to maxDiffusionNumber";
        out = Policy{weight, donor != 0};
        return nullptr;
    }
};

template<class R> struct EddyTransport { R viscosity, conductivity; };

template<class R>
UGKP_STABILITY_HD inline EddyTransport<R> interpolateEddy
(
    R w, R muOwner, R muNeighbour, R cpOwner, R cpNeighbour, R prandtl
)
{
    return {w*muOwner + (R(1)-w)*muNeighbour,
        (w*cpOwner*muOwner + (R(1)-w)*cpNeighbour*muNeighbour)/prandtl};
}

// The largest *mass* conductance bounds normal momentum, internal energy
// and both SST equations. A face is counted once for each incident cell.
template<class R>
UGKP_STABILITY_HD inline R conductance
(
    R mu, R lambda, EddyTransport<R> turbulent, R cv, R sstSigma,
    R area, R inverseDistance
)
{
    const R momentum = (R(4)/R(3))*(mu+turbulent.viscosity);
    const R thermal = (lambda+turbulent.conductivity)/cv;
    const R scalar = mu + sstSigma*turbulent.viscosity;
    const R gas = momentum > thermal ? momentum : thermal;
    return (gas > scalar ? gas : scalar)*area*inverseDistance;
}

// On sum dY_i = 0 the mixture-averaged diffusion operator
// (I - Y 1^T) diag(D_i) has non-negative eigenvalues bounded by max D_i.
// In sqrt(Y) coordinates it is a projected diagonal on the orthogonal
// complement of sqrt(Y). Zero fractions follow by continuity.
template<class R,int N>
UGKP_STABILITY_HD inline R speciesMobilityBound(const R (&molecular)[N],R rho,R nut,R sc)
{
    if constexpr(N<2)return R(0);
    if(!(rho>0&&nut>=0&&sc>0))return std::numeric_limits<R>::quiet_NaN();
    R largest=0;
    for(int k=0;k<N;++k){
        if(!(molecular[k]>=0))return std::numeric_limits<R>::quiet_NaN();
        if(molecular[k]>largest)largest=molecular[k];
    }
    return rho*(largest+nut/sc);
}

template<class R>
UGKP_STABILITY_HD inline R combinedCourant
(
    R acoustic, R weight, R dt, R sumConductance, R mass
)
{
    return acoustic + weight*dt*sumConductance/mass;
}

// Donor-only budget. A receiving cell may not finance another outgoing
// transfer. Reserve stock only for rounding, never as a material coefficient.
template<class R>
UGKP_STABILITY_HD inline R fraction(R available, R demand, R reserve, bool reserveAtThreshold)
{
    if (!(demand > R(0))) return R(1);
    if (available <= R(0)) return R(0);
    if (demand <= (reserveAtThreshold ? available*reserve : available)) return R(1);
    return reserve*(available/demand);
}

// Split the already accepted gas mass flux from the transport of the
// intensive quantity above its lower bound b. A uniform k=b or omega=b
// must follow continuity, even when a cell receives and sends mass at once.
template<class R>
UGKP_STABILITY_HD inline R excessFlux(R scalarFlux, R massFlux, R b)
{
    return scalarFlux-b*massFlux;
}

template<class R>
UGKP_STABILITY_HD inline R implicitDonor
(
    R stock, R production, R decay, R floorNow, R floorAfterOnOldVolume,
    R dt, R volume, R outgoingExcess
)
{
    const R available = (stock-floorNow) + dt*(production-decay*floorAfterOnOldVolume);
    const R demand = dt*(outgoingExcess/volume);
    return fraction(available, demand, R(1)-R(32)*std::numeric_limits<R>::epsilon(), true);
}

// Rearrangement of the same implicit destruction equation, using exactly
// the published mass and ALE ratio. Keep a source-only floor violation
// visible to the caller. The face limiter cannot repair a local sink.
template<class R>
UGKP_STABILITY_HD inline R advanceExcess
(
    R stock, R production, R decay, R floorNow, R floorAfter,
    R dt, R volumeRatio, R fluxScale, R signedExcess
)
{
    const R delta=(stock-floorNow)*volumeRatio + fluxScale*signedExcess
        + dt*(production*volumeRatio-decay*floorAfter);
    return floorAfter+delta/(R(1)+dt*decay);
}

template<class R>
UGKP_STABILITY_HD inline R directedFlux(R flux, int owner, int neighbour, const R* scale)
{
    const int donor = flux > R(0) ? owner : neighbour;
    return donor < 0 ? flux : flux*scale[donor];
}

}} // namespace ugkwp::transport

#undef UGKP_STABILITY_HD

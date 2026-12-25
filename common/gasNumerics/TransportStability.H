#pragma once

#include "../gasWall/WallFamily.H"
#include "../gpu/CompensatedArithmetic.H"
#include <cmath>
#include <limits>

#if defined(__CUDACC__)
# define UGKP_STABILITY_HD __host__ __device__
#else
# define UGKP_STABILITY_HD
#endif

namespace ugkwp { namespace transport {

struct Policy
{
    double diffusionWeight = 0;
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
    bool sst;
    gaswall::WallFamily wall;
    bool adaptive;
    int refresh;
    bool equilibriumOde=false;

    bool volumeClosure() const
    {
        return wall==gaswall::WallFamily::LowRe || gaswall::usesAlgebraicWallFunction(int(wall))
            || (wall==gaswall::WallFamily::BoundaryLayer && equilibriumOde);
    }
    bool donorSupported() const { return sst && volumeClosure(); }
    bool diffusionSupported() const { return volumeClosure() && adaptive && refresh==1; }
    bool correctionSupported() const
    {
        return sst && (adaptive ? diffusionSupported() : volumeClosure());
    }
    double defaultDiffusionNumber() const
    {
        return sst && diffusionSupported() ? 1. : 0.;
    }

    const char* resolve(double co, double diffusion, int donor, Policy& out) const
    {
        if (donor != 0 && donor != 1)
            return "gasTimeStep.limitSstOutflow must be 0 or 1";
        if (donor && !donorSupported())
            return "gasTimeStep.limitSstOutflow needs SST with lowRe, wallFunction or equilibriumOde";
        if (!std::isfinite(diffusion) || diffusion < 0)
            return "gasTimeStep.maxDiffusionNumber must be finite and nonnegative";
        if (diffusion > 0 && !diffusionSupported())
            return "diffusion control needs lowRe, wallFunction or equilibriumOde, adjustTimeStep yes and courantUpdateInterval 1";
        const double weight = diffusion > 0 ? co / diffusion : 0.;
        if (diffusion > 0 && (!(weight > 0) || !std::isfinite(weight)))
            return "invalid ratio of maxCo to maxDiffusionNumber";
        out = Policy{weight, donor != 0};
        return nullptr;
    }
};

template<class R>
UGKP_STABILITY_HD inline R stageBlend(R initial,R stage,R weight)
{
    const R increment=stage-initial;
    return std::isfinite(increment) ? std::fma(weight,increment,initial)
        : std::fma(weight,stage,std::fma(-weight,initial,initial));
}

// Q1 = Q0 + Q0*(V0-V1)/V1 + dt*F/V1. Keeping the small relative
// change separate avoids rounding V0/V1 to unity before accumulating it.
template<class R>
UGKP_STABILITY_HD inline ugkp::gpu::CompensatedValue<R> windowIncrement(
    R previous,R carry,R relativeChange,R scale,R flux)
{
    ugkp::gpu::CompensatedValue<R> q{previous,std::fma(relativeChange,carry,carry)};
    q.add(std::fma(relativeChange,previous,scale*flux));
    return q;
}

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

template<class R>
UGKP_STABILITY_HD inline R fraction(R available, R demand, R reserve, bool reserveAtThreshold)
{
    if (!(demand > R(0))) return R(1);
    if (available <= R(0)) return R(0);
    if (demand <= (reserveAtThreshold ? available*reserve : available)) return R(1);
    return reserve*(available/demand);
}

template<class R>
UGKP_STABILITY_HD inline R excessFlux(R scalarFlux, R massFlux, R b)
{
    return scalarFlux-b*massFlux;
}

template<class R>
UGKP_STABILITY_HD inline void explicitStageSource
(
    R stock, R lower, R dt, R& production, R& decay
)
{
    const R net=production-decay*stock;
    if (stock-lower+dt*net>=R(0))
    {
        production=net;
        decay=R(0);
    }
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

}}

#undef UGKP_STABILITY_HD

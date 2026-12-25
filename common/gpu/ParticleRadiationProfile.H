#pragma once

#include "RadiationPrecision.H"
#include "../GpuParticleCaloric.H"
#include "../GpuParticleThermalCarry.H"
#include "../wall/ParticleWallState.H"
#include <cmath>

#if defined(__CUDACC__)
#define UGKP_RADIATION_PROFILE_HD __host__ __device__
#else
#define UGKP_RADIATION_PROFILE_HD
#endif

namespace ugkp { namespace gpu {

// A supplied cell directory can describe resident slots in physical order or
// an explicit base map. The fallback belongs to the independently built CSR.
template<class View>
UGKP_RADIATION_PROFILE_HD inline const int* radiationDirectoryIndices(
    const View& view, const int* fallback)
{
    return view.cellOffsets ? view.preBaseParticleIndex : fallback;
}

UGKP_RADIATION_PROFILE_HD inline bool radiationWallBound(unsigned char wallState)
{
    using namespace Foam::gpuThermal;
    return wallState == particleWallDeposited || wallState == particleWallTransientRebound
        || wallState == particleWallTransientDeposit;
}

UGKP_RADIATION_PROFILE_HD inline bool radiationParticleEligible(int status, unsigned char wallState)
{
    return status == 1 && (wallState == Foam::gpuThermal::particleWallMobile || radiationWallBound(wallState));
}

template<class Real>
struct RadiationPublicationBounds
{
    Real minimum, maximum;
};

template<class Real, class Caloric>
UGKP_RADIATION_PROFILE_HD RadiationPublicationBounds<Real> radiationPublicationBounds
(
    const ugkwp::ParticleThermalCarry<Real>& state,
    Real minimum, Real maximum, const Caloric& law
)
{
    // Contact and other energy updates can leave a particle outside the
    // nominal interval. Its incoming state is part of the radiation bracket.
    // A publication must not inject the energy needed to reach a bound.
    const Real entry = Real(ugkwp::effectiveParticleTemperature(state, law));
    return {entry < minimum ? entry : minimum, entry > maximum ? entry : maximum};
}

struct ColdRadiationProfile
{
    const GpuReal* enthalpy = nullptr;
    int nodes = 0;
    const GpuReal* meanRemainder=nullptr;
    UGKP_RADIATION_PROFILE_HD RadiationReal fixedOffset()const{
        return meanRemainder?RadiationReal(*meanRemainder):RadiationReal(0);
    }
};

struct ParticleRadiationColdProfiles
{
    int faces = 0;
    const int* face = nullptr;
    const unsigned char* interaction = nullptr;
    const int* axialSlot = nullptr;
    const GpuReal* axialEnthalpy = nullptr;
    ugkwp::ParticleCaloric caloric{};
    const GpuReal* axialMeanRemainder=nullptr;

    UGKP_RADIATION_PROFILE_HD ColdRadiationProfile profile(int particle, unsigned char wallState) const
    {
        using namespace Foam::gpuThermal;
        if (!radiationWallBound(wallState) || !interaction || !face) return {};
        const int wallFace = face[particle];
        if (wallFace < 0 || wallFace >= faces) return {};
        if (interaction[wallFace] == particleWallSolidifyingDeposition)
        {
            const int slot = axialSlot ? axialSlot[particle] : particle;
            return {axialEnthalpy && slot >= 0 ? axialEnthalpy + slot*coldWallAxialNodeCount : nullptr,
                coldWallAxialNodeCount,axialMeanRemainder&&slot>=0?axialMeanRemainder+slot:nullptr};
        }
        return {};
    }
};

template<class Real>
UGKP_RADIATION_PROFILE_HD inline Real coldProfileCapacityToBound
(Real oldEnthalpy,Real bound,bool heating,Real carry=0)
{
    const Real available = (bound-oldEnthalpy)-carry;
    return (heating ? available > 0 : available < 0) ? available : Real(0);
}

UGKP_RADIATION_PROFILE_HD inline RadiationReal coldNodeSpecificCapacity
(const GpuReal* enthalpy, int count, RadiationReal carry, RadiationReal bound, bool heating)
{
    if (!enthalpy || count <= 0) return RadiationReal(NAN);
    RadiationReal total=0;
    RadiationReal minimum=enthalpy[0];
    for (int node=0; node<count; ++node)
    {
        const RadiationReal value=enthalpy[node];
        total+=value;
        if (value<minimum) minimum=value;
    }
    const RadiationReal capacity=coldProfileCapacityToBound(total/RadiationReal(count),bound,heating,carry);
    if (heating) return capacity;
    const RadiationReal nodeCapacity=coldProfileCapacityToBound(minimum,RadiationReal(0),false,carry);
    return capacity>nodeCapacity?capacity:nodeCapacity;
}

UGKP_RADIATION_PROFILE_HD inline RadiationReal coldProfileSpecificCapacity
(ColdRadiationProfile profile,RadiationReal bound,bool heating)
{
    return coldNodeSpecificCapacity(profile.enthalpy,profile.nodes,profile.fixedOffset(),bound,heating);
}

struct ColdRadiationSample
{
    RadiationReal temperature = 0;
    RadiationReal heat = 0;
    RadiationReal grid = 0;
    RadiationReal carry = 0;
    bool valid = false;
};

UGKP_RADIATION_PROFILE_HD inline ColdRadiationSample sampleColdRadiationProfile
(
    ColdRadiationProfile profile,RadiationReal bound,bool heating,RadiationReal fraction,
    const ugkwp::ParticleCaloric& law,GpuReal* publish=nullptr
)
{
    const auto* enthalpy=profile.enthalpy;
    const int count=profile.nodes;
    RadiationReal carry=0,fixedOffset=profile.fixedOffset();
    if (!enthalpy || count <= 0 || !std::isfinite(fraction) || fraction < 0 || fraction > 1) return {};
    constexpr bool compensated=sizeof(RadiationReal)==sizeof(float);
    if constexpr(sizeof(RadiationReal)==sizeof(float)){
        carry+=fixedOffset;
        fixedOffset=0;
    }
    const RadiationReal heat = fraction == 0 ? RadiationReal(0)
        : fraction*coldNodeSpecificCapacity(enthalpy,count,carry+fixedOffset,bound,heating);
    RadiationReal mean = 0, change = 0, grid = 0;
    for (int node=0; node<count; ++node)
    {
        const RadiationReal old = enthalpy[node];
        const GpuReal stored = fraction == 0 ? enthalpy[node] : GpuReal(old+(carry+heat));
        if (!std::isfinite(stored)) return {};
        mean += stored;
        change += RadiationReal(stored)-old;
        if constexpr (!compensated)
        {
            const GpuReal adjacent=std::nextafter(stored,heating?GpuReal(INFINITY):-GpuReal(INFINITY));
            grid+=std::abs(RadiationReal(adjacent)-stored);
        }
    }
    const RadiationReal inverseCount = RadiationReal(1)/RadiationReal(count);
    const RadiationReal storageChange = change*inverseCount;
    const RadiationReal nextCarry = compensated
        ? (std::fabs(heat)>=std::fabs(carry)?(heat-storageChange)+carry:(carry-storageChange)+heat)
        : RadiationReal(0);
    const RadiationReal effectiveEnthalpy=(mean*inverseCount+nextCarry)+fixedOffset;
    if constexpr (compensated)
        grid=std::abs(std::nextafter(effectiveEnthalpy,heating
            ? RadiationReal(INFINITY) : -RadiationReal(INFINITY))-effectiveEnthalpy);
    else
        grid*=inverseCount;
    const RadiationReal temperature=law.temperature(effectiveEnthalpy);
    const RadiationReal accepted = storageChange+(nextCarry-carry);
    if (!std::isfinite(temperature) || !std::isfinite(accepted) || !std::isfinite(grid)) return {};
    if (publish && fraction != 0)
    {
        for (int node=0; node<count; ++node)
        {
            const RadiationReal old = enthalpy[node];
            publish[node] = GpuReal(old+(carry+heat));
        }
    }
    return {temperature,accepted,grid,nextCarry,true};
}

template<class View,class Sample>
UGKP_RADIATION_PROFILE_HD void accumulateColdRadiationResponse
(
    const View& view,int particle,ColdRadiationProfile profile,
    RadiationReal fraction,bool heating,Sample& result
)
{
    const auto& law=view.coldProfiles.caloric;
    const RadiationReal bound=law.enthalpy(heating?view.maximumTemperature:view.minimumTemperature);
    const auto trial=sampleColdRadiationProfile(profile,bound,heating,fraction,law);
    const RadiationReal capacity=coldProfileSpecificCapacity(profile,bound,heating);
    result.mass+=view.mass[particle];
    result.temperature+=view.mass[particle]*(trial.valid?trial.temperature:RadiationReal(NAN));
    result.energy+=view.mass[particle]*fraction*capacity;
}

}}
#undef UGKP_RADIATION_PROFILE_HD

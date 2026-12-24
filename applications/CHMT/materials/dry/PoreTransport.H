#ifndef CHMT_DRY_PORE_TRANSPORT_H
#define CHMT_DRY_PORE_TRANSPORT_H
#include "Types.H"
#include "../../../../common/gasTransport/SpeciesBalance.H"

namespace chmt { namespace dry {

template<std::size_t Ns>
struct PoreFaceState {
    std::array<PhysicalReal,Ns> massFraction{};
    PhysicalReal density=0;ThermalReal temperature=0;
};

template<std::size_t Ns>
struct PoreFlux {
    std::array<PhysicalReal,Ns> advection{};
    std::array<PhysicalReal,Ns> diffusion{};
    std::array<PhysicalReal,Ns> species{};
    std::array<ThermalReal,Ns> speciesEnergy{};
    ThermalReal conductionEnergy=0;
    ThermalReal energy=0;
    PhysicalReal darcyVelocity=0;

    PhysicalReal diffusionLossLeft=0, diffusionLossRight=0;
    PhysicalReal suctionDiffusionConductance=0;
};

CHMT_DRY_HD inline PhysicalReal darcyVelocity(PhysicalReal permeability, PhysicalReal viscosity,
    PhysicalReal pressureGradient, PhysicalReal density, PhysicalReal gravityNormal=0)
{
    return -permeability/viscosity*(pressureGradient-density*gravityNormal);
}

template<std::size_t Ns, class GasThermo>
CHMT_DRY_HD PoreFlux<Ns> poreFaceFlux(const PoreFaceState<Ns>& left,
    const PoreFaceState<Ns>& right, PhysicalReal distance,
    PhysicalReal superficialVelocity, const std::array<PhysicalReal,Ns>& effectiveDiffusivity,
    PhysicalReal effectiveConductivity, const GasThermo& gas,
    const PoreFaceState<Ns>* advectiveDonor=nullptr)
{
    PoreFlux<Ns> out;
    out.darcyVelocity=superficialVelocity;
    PhysicalReal raw[Ns];
    const PhysicalReal faceDensity=PhysicalReal(.5)*(left.density+right.density);
    PhysicalReal rawSum=0, maximumDiffusivity=0;
    for(std::size_t s=0;s<Ns;++s) {
        if(effectiveDiffusivity[s]>maximumDiffusivity)maximumDiffusivity=effectiveDiffusivity[s];
        const auto gradient=(right.massFraction[s]-left.massFraction[s])/distance;
        raw[s]=-faceDensity*effectiveDiffusivity[s]*gradient;
        rawSum+=raw[s];
    }

    const PhysicalReal diagonal=faceDensity*maximumDiffusivity/distance;
    out.diffusionLossLeft=diagonal+(rawSum<0?-rawSum:0);
    out.diffusionLossRight=diagonal+(rawSum>0?rawSum:0);
    const auto& correctionDonor=rawSum<=0 ? left : right;
    if constexpr(Ns==2)out.suctionDiffusionConductance=faceDensity*(
        correctionDonor.massFraction[0]*effectiveDiffusivity[1]+
        correctionDonor.massFraction[1]*effectiveDiffusivity[0])/distance;
    // For N>2 a single number cannot represent the coupled diffusion
    // Jacobian. Use the gas-side loss bound for the implicit response only.
    // At convergence the reference trace equals the trace and this term
    // vanishes. The actual flux below always uses each species coefficient.
    if constexpr(Ns>2)out.suctionDiffusionConductance=out.diffusionLossRight;
    ugkwp::projectDiffusiveFlux(correctionDonor.massFraction.data(),raw,rawSum,out.diffusion.data());
    const auto& donor=advectiveDonor?*advectiveDonor:(superficialVelocity>=0?left:right);
    const ThermalReal faceTemperature=ThermalReal(.5)*(left.temperature+right.temperature);
    out.conductionEnergy=-ThermalReal(effectiveConductivity)*(right.temperature-left.temperature)/ThermalReal(distance);
    out.energy=out.conductionEnergy;
    for(std::size_t s=0;s<Ns;++s) {
        out.advection[s]=superficialVelocity*donor.density*donor.massFraction[s];
        out.species[s]=out.advection[s]+out.diffusion[s];
        out.speciesEnergy[s]=ThermalReal(out.advection[s])*ThermalReal(gas.enthalpy(s,donor.temperature))
            +ThermalReal(out.diffusion[s])*ThermalReal(gas.enthalpy(s,faceTemperature));
        out.energy+=out.speciesEnergy[s];
    }
    return out;
}

template<std::size_t Nc, std::size_t Ns>
CHMT_DRY_HD void exchangePoreFlux(MaterialState<Nc,Ns>& left, MaterialState<Nc,Ns>& right,
    const PoreFlux<Ns>& flux, PhysicalReal area, PhysicalReal dt)
{
    const PhysicalReal weight=area*dt;
    for(std::size_t s=0;s<Ns;++s) {
        const PhysicalReal mass=weight*flux.species[s];
        left.poreMass[s]-=mass;right.poreMass[s]+=mass;
    }
    const ThermalReal energy=ThermalReal(area)*ThermalReal(dt)*flux.energy;
    left.energy-=energy;right.energy+=energy;
}
} }
#endif

#pragma once
#include "RadiationPrecision.H"
#include "../GpuParticleThermalCarry.H"
#include <cmath>
#include "MaterialPublicationResolution.H"
#include "CompensatedArithmetic.H"
#include "ParticleRadiationProfile.H"
#if defined(__CUDACC__)
#define UGKP_ANCHORED_RAD_HD __host__ __device__
#else
#define UGKP_ANCHORED_RAD_HD
#endif
namespace ugkp { namespace gpu {


template<class Real> struct RadiationEntryParticle {
    Real mass=0;
    ugkwp::ParticleThermalCarry<Real> thermal{};
    bool eligible=false;
    ColdRadiationProfile profile{};
};
template<class Real> struct RadiationEnergyDomain {
    Real lower=0,upper=0,mass=0,entryTemperature=0;
    Real entryTemperatureGridAllowance=0,massLow=0;
    UGKP_ANCHORED_RAD_HD bool contains(Real q)const{return q>=lower&&q<=upper;}
};
template<class Real> struct AnchoredRadiationSample {
    Real requestedEnergy=0,actualEnergy=0,temperature=0,mass=0,fraction=0;
    Real temperatureGridAllowance=0;
    RadiationEnergyDomain<Real> domain{};
    bool withinDomain=false,publicationValid=true;
};
struct SerialAnchorSum {
    static constexpr int rank=0,width=1;
    template<class... Values> UGKP_ANCHORED_RAD_HD void combine(bool&,Values&...)const {}
    template<class Real,class Term>
    UGKP_ANCHORED_RAD_HD Real orderedSum(int count,Term term,bool& valid)const {
        Real total=0;
        for(int i=0;i<count;++i)total+=term(i,valid);
        return total;
    }
};
template<class Real,class Caloric,class Entries=const RadiationEntryParticle<Real>*>
struct AnchoredParticleRadiationResponse {
    Entries entries{};
    int count=0;
    Real minimumTemperature=0,maximumTemperature=0;
    Caloric caloric{};
    ugkwp::ParticleCaloric coldCaloric{};
    UGKP_ANCHORED_RAD_HD ColdRadiationSample profileSample
    (const RadiationEntryParticle<Real>& p,Real fraction,bool heating)const {
        return sampleColdRadiationProfile(p.profile,
            coldCaloric.enthalpy(heating?maximumTemperature:minimumTemperature),heating,fraction,coldCaloric);
    }
    UGKP_ANCHORED_RAD_HD Real entryTemperature(const RadiationEntryParticle<Real>& p)const {
        return p.profile.nodes?profileSample(p,Real(0),true).temperature
            : Real(ugkwp::effectiveParticleTemperature(p.thermal,caloric));
    }
    UGKP_ANCHORED_RAD_HD Real enthalpyDerivative(const RadiationEntryParticle<Real>& p,Real temperature)const {
        return p.profile.nodes?Real(coldCaloric.enthalpyDerivative(temperature))
            : Real(caloric.enthalpyDerivative(temperature));
    }
    UGKP_ANCHORED_RAD_HD Real specificCapacity(const RadiationEntryParticle<Real>& p,bool heating)const {
        if(p.profile.nodes)
            return coldProfileSpecificCapacity(p.profile,
                coldCaloric.enthalpy(heating?maximumTemperature:minimumTemperature),heating);
        const Real base=caloric.enthalpy(p.thermal.temperature);
        const Real carry=Real(p.thermal.specificEnthalpyResidual);

        return coldProfileCapacityToBound<Real>(base,caloric.enthalpy(heating?maximumTemperature:minimumTemperature),heating,carry);
    }
    template<class Sum=SerialAnchorSum>
    UGKP_ANCHORED_RAD_HD RadiationEnergyDomain<Real> domain(Sum sum={})const {
        RadiationEnergyDomain<Real> d;
        CompensatedValue<Real> lower,upper,mass,temperatureMass,grid;
        const unsigned end=count>0?unsigned(count):0;
        for(unsigned i=sum.rank;i<end;i+=sum.width){
            const auto p=entries[i];
            if(!p.eligible)continue;
            if(p.profile.nodes){
                const auto sample=profileSample(p,Real(0),true);
                grid.addProduct(p.mass,sample.grid);
                temperatureMass.addProduct(p.mass,sample.temperature);
            }else{
                const auto bounds=radiationPublicationBounds(p.thermal,minimumTemperature,maximumTemperature,caloric);
                const Real resolution=publicationTemperatureGrid<Real>
                    (p.thermal.temperature,bounds.minimum,bounds.maximum,caloric);
                grid.addProduct(p.mass,resolution);
                temperatureMass.addProduct(p.mass,Real(ugkwp::effectiveParticleTemperature(p.thermal,caloric)));
            }
            lower.addProduct(p.mass,specificCapacity(p,false));
            upper.addProduct(p.mass,specificCapacity(p,true));
            mass.add(p.mass);
        }
        bool valid=true;
        sum.combine(valid,lower,upper,mass,temperatureMass,grid);
        d.lower=lower.high;d.upper=upper.high;d.mass=mass.high;d.massLow=mass.low;
        d.entryTemperatureGridAllowance=grid.high;
        if(d.mass>Real(0))d.entryTemperature=temperatureMass.dividedBy(mass).high;
        return d;
    }
    UGKP_ANCHORED_RAD_HD AnchoredRadiationSample<Real> operator()(Real q)const {return evaluate(q,domain());}
    template<class Sum=SerialAnchorSum>
    // Keep the per-trial scan in the caller so its particle view stays local.
#if defined(__CUDACC__)
    __forceinline__
#endif
    UGKP_ANCHORED_RAD_HD AnchoredRadiationSample<Real> evaluate(
        Real q,const RadiationEnergyDomain<Real>& cachedDomain,Sum sum={})const {
        AnchoredRadiationSample<Real> out;out.requestedEnergy=q;out.domain=cachedDomain;out.mass=out.domain.mass;
        out.temperatureGridAllowance=out.domain.entryTemperatureGridAllowance;
        out.withinDomain=out.domain.contains(q);

        if(!out.withinDomain)return out;
        const bool heating=q>=Real(0);
        const Real bound=heating?out.domain.upper:out.domain.lower;
        out.fraction=bound!=Real(0)?q/bound:Real(0);
        CompensatedValue<Real> energy,temperatureMass,grid{sum.rank==0?out.domain.entryTemperatureGridAllowance:Real(0),0};
        const unsigned end=count>0?unsigned(count):0;
        for(unsigned i=sum.rank;i<end;i+=sum.width){
            const auto p=entries[i];
            if(!p.eligible)continue;
            if(p.profile.nodes){
                const auto sample=profileSample(p,out.fraction,heating);
                out.publicationValid=out.publicationValid&&sample.valid;
                energy.addProduct(p.mass,sample.heat);
                grid.addProduct(p.mass,sample.grid);
                temperatureMass.addProduct(p.mass,sample.temperature);
                continue;
            }
            auto candidate=p.thermal;
            const Real dq=out.fraction*specificCapacity(p,heating);
            const auto bounds=radiationPublicationBounds(candidate,minimumTemperature,maximumTemperature,caloric);
            const auto published=ugkwp::publishParticleThermalHeat(candidate,dq,bounds.minimum,bounds.maximum,caloric);
            out.publicationValid=out.publicationValid&&published.valid;
            energy.addProduct(p.mass,Real(published.acceptedSpecificHeat));
            const Real resolution=publicationTemperatureGrid<Real>
                (candidate.temperature,bounds.minimum,bounds.maximum,caloric);
            grid.addProduct(p.mass,resolution);
            temperatureMass.addProduct(p.mass,Real(ugkwp::effectiveParticleTemperature(candidate,caloric)));
        }
        sum.combine(out.publicationValid,energy,temperatureMass,grid);
        out.actualEnergy=energy.high;
        out.temperatureGridAllowance=grid.high;
        if(out.mass>Real(0))out.temperature=temperatureMass.dividedBy({out.mass,out.domain.massLow}).high;
        return out;
    }
};
}}
#undef UGKP_ANCHORED_RAD_HD

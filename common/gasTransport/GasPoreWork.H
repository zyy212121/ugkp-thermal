#pragma once
#include <algorithm>
#include "GasEnergy.H"
#include "MixtureThermo.H"
#include "GasStateView.H"

namespace ugkwp
{
// The fixed-composition pore step is adiabatic: d(m e) = -p dV at fixed m.
// The two endpoints supply the same pressure work to the extensive energy
// balance; the change of storage volume alone must not create or remove mass.
template<class R> UGKWP_GAS_HD inline R poreLogRatio(R from, R to)
{
    const R delta = (to-from)/from;
    return std::abs(delta)<R(0.5) ? std::log1p(delta) : std::log(to)-std::log(from);
}

template<class R, class Table>
UGKWP_GAS_HD inline R poreCvEntropySegment(const Table* c, bool nasa, R gasR, R a, R b)
{
    const R logRatio = poreLogRatio(a,b), delta = b-a;
    if (!nasa) return (R(c[0])-gasR)*logRatio + R(c[1])*delta;
    const R ab=a*b, sum=a+b, a2=a*a, b2=b*b;
    return gasR*((R(c[0])-R(1))*logRatio + delta*(R(c[1])+R(c[2])*sum/R(2)
        +R(c[3])*(a2+ab+b2)/R(3)+R(c[4])*sum*(a2+b2)/R(4)));
}

template<int N,class R,class Table>
UGKWP_GAS_HD inline R poreEntropyChange(const R (&mass)[N], R from, R to,
    const SpeciesThermoView<Table,N>& view)
{
    R change=0;
    for (int k=0;k<N;++k)
    {
        if (mass[k]==R(0)) continue;
        const auto& sp=view.species[k];
        const auto* coef=view.coefficients+sp.coefficientOffset;
        const R gasR=universalGasConstant<R>()/R(sp.molarMass);
        const bool nasa=sp.model==SpeciesThermoModel::NASA7;
        if (nasa && std::max(from,to)>R(sp.midTemperature)
            && view.coefficientCount-sp.coefficientOffset<12)
            return std::numeric_limits<R>::quiet_NaN();
        const R lo=std::min(from,to), hi=std::max(from,to), split=R(sp.midTemperature);
        R integral;
        if (nasa && lo<split && split<hi)
            integral=poreCvEntropySegment(coef,true,gasR,lo,split)
                    +poreCvEntropySegment(coef+7,true,gasR,split,hi);
        else
            integral=poreCvEntropySegment(coef+(nasa && lo>=split ? 7 : 0),nasa,gasR,lo,hi);
        change+=mass[k]*(to>=from ? integral : -integral);
    }
    return change;
}

template<class State,class R>
UGKWP_GAS_HD inline bool poreInternalAfter(const State& s,int c,R ratio,R logRatio,
    R internal,R& scaledInternal)
{
    constexpr int N=GasStateTraits<State>::speciesCount;
    if constexpr (N>0)
    {
        if (mixtureGasActive(s))
        {
            const auto& gas=s.gasSpecies;
            R present[N], gasR=0;
            for (int k=0;k<N;++k)
            {
                if (!gasThermoDetail::validMetadata(k,gas.thermo)) return false;
                present[k]=R(gas.rho[k*s.nCells+c]);
                if (!(present[k]>=R(0))) return false;
                gasR+=present[k]*universalGasConstant<R>()/R(gas.thermo.species[k].molarMass);
            }
            const R t0=R(s.Tgas[c]), target=gasR*logRatio;
            R lowT, highT;
            const auto controls=castThermoControls<R>(gas.thermoControls);
            mixtureTemperatureBounds(gas.thermo,controls,lowT,highT);
            if (!(t0>R(0) && gasR>R(0)) || !gasFinite(target)) return false;
            R lo=target<R(0) ? lowT : t0;
            R hi=target>R(0) ? highT : t0;
            if (!(t0>=lowT && t0<=highT && hi>=lo && hi>R(0))) return false;
            // T=0 bounds an open positive-temperature interval; log(T) tends to -infinity.
            if ((lo>R(0) && !(poreEntropyChange(present,t0,lo,gas.thermo)<=target))
                || !(poreEntropyChange(present,t0,hi,gas.thermo)>=target)) return false;
            // Monotone at positive cv. Each bisection brackets the same entropy,
            // across polynomial breakpoints and without requiring reference entropy.
            for (;;)
            {
                const R mid=lo+(hi-lo)/R(2);
                if (!(mid>lo && mid<hi)) break;
                const R value=poreEntropyChange(present,t0,mid,gas.thermo);
                if (!gasFinite(value)) return false;
                if (value<target) lo=mid; else hi=mid;
            }
            const R t=lo>R(0) && std::abs(poreEntropyChange(present,t0,lo,gas.thermo)-target)
                     <=std::abs(poreEntropyChange(present,t0,hi,gas.thermo)-target) ? lo : hi;
            R e0=0, e1=0, cv=0;
            if (evaluateMixtureEnergy(present,t0,gas.thermo,e0,cv)!=ThermoStatus::Success || !(cv>0)
                || evaluateMixtureEnergy(present,t,gas.thermo,e1,cv)!=ThermoStatus::Success || !(cv>0))
                return false;
            // Keep the conserved energy datum even for nonzero formation enthalpies.
            scaledInternal=ratio*(internal+(e1-e0));
            return gasFinite(scaledInternal);
        }
    }
    if (!(internal>R(0) && s.gammaGas>R(1))) return false;
    scaledInternal=(internal*ratio)*std::exp((R(s.gammaGas)-R(1))*logRatio);
    return gasFinite(scaledInternal) && scaledInternal>R(0);
}

template<class State,class R>
UGKWP_GAS_HD inline bool gasPoreUpdate(const State& s,int c,R oldVoid,R newVoid,
    R& density,R& mx,R& my,R& mz,GasEnergyScalar<State>& energy)
{
    using E=GasEnergyScalar<State>;
    if (!(oldVoid>R(0) && oldVoid<=R(1) && newVoid>R(0) && newVoid<=R(1))) return false;
    const R gain=oldVoid/newVoid;
    const E rho=s.rho[c];
    if (!(rho>E(0)) || !gasFinite(gain)) return false;
    const E kinetic=gasKineticEnergyFromMomentum(rho,E(s.rhoUx[c]),E(s.rhoUy[c]),E(s.rhoUz[c]));
    const E internal=s.rhoE[c]-kinetic;
    E updated;
    if (!poreInternalAfter(s,c,E(gain),poreLogRatio(E(newVoid),E(oldVoid)),internal,updated)) return false;
    density=s.rho[c]*gain;
    mx=s.rhoUx[c]*gain; my=s.rhoUy[c]*gain; mz=s.rhoUz[c]*gain;
    if (!(density>R(0)) || !gasFinite(density)) return false;
    const E newKinetic=gasKineticEnergyFromMomentum(E(density),E(mx),E(my),E(mz));
    energy=newKinetic+updated;
    return gasFinite(energy) && (mixtureGasActive(s) || energy>newKinetic);
}
}

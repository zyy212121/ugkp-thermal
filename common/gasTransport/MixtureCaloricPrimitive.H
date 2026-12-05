#pragma once

#include "MixtureThermo.H"
#include "../gpu/CompensatedArithmetic.H"

namespace ugkwp {

// Finish the caloric inversion in conservative-energy coordinates. Rounding the
// temperature first can give different pressures at a common pressure equilibrium.
template<class Real>
struct MixtureCaloricPrimitive
{
    using Pair = ugkp::gpu::CompensatedValue<Real>;
    Pair energyDensity{}, cvDensity{}, gasConstantDensity{};
    bool valid = true;

    template<class TableReal, int Ns>
    UGKWP_GAS_HD void add(int k, Real mass, Real temperature, Real cp,
        const SpeciesThermoView<TableReal,Ns>& view)
    {
        const auto& sp = view.species[k];
        const Real R = universalGasConstant<Real>()/Real(sp.molarMass);
        gasConstantDensity.addProduct(mass, R);
        cvDensity.addProduct(mass, Pair{cp,0}.shifted(-R));

        const bool linear = sp.model == SpeciesThermoModel::LinearCp;
        const int segment = !linear && temperature > sp.midTemperature ? 7 : 0;
        const int offset = sp.coefficientOffset + segment;
        if (offset < 0 || view.coefficientCount - offset < (linear ? 3 : 6))
        {
            valid = false;
            return;
        }

        const auto* c = view.coefficients + offset;
        Pair energy;
        if (linear)
        {
            // e = h0 + T*(cp0 - R + cp1*T/2).
            energy = Pair{Real(c[0]),0}.shifted(-R);
            energy.addProduct(Real(c[1])*Real(0.5), temperature);
            energy = energy.times(temperature).shifted(Real(c[2]));
        }
        else
        {
            // NASA7 e/R = a6 + T*(a1 - 1 + T*(a2/2 + ... + T*a5/5)).
            energy = Pair{Real(c[4])/Real(5),0};
            for (int j = 3; j > 0; --j)
                energy = energy.times(temperature).shifted(Real(c[j])/Real(j+1));
            energy = energy.times(temperature).shifted(Real(c[0])).shifted(Real(-1));
            energy = energy.times(temperature).shifted(Real(c[5])).times(R);
        }
        energyDensity.addProduct(mass, energy);
    }

    template<class TableReal, int Ns, class Primitive>
    UGKWP_GAS_HD void refine(const Real* masses, Real energy, Real density,
        const SpeciesThermoView<TableReal,Ns>& view, const ThermoInversionControls<Real>& ctl,
        Real& temperature, Primitive& pressure, Primitive& cp, Primitive& gasConstant) const
    {
        if (!valid || !(cvDensity.high > 0) || !(gasConstantDensity.high > 0)) return;
        const Pair correction = Pair{energy,0}.minus(energyDensity).dividedBy(cvDensity);
        const Pair root = correction.shifted(temperature);
        if (!gasFinite(correction.high) || !(root.high > 0)
            || ::fabs(correction.high) > ctl.absoluteTemperatureTolerance
                + ctl.relativeTemperatureTolerance*::fabs(temperature)) return;

        Real capacity = cvDensity.high;
        if (root.high != temperature)
        {
            Real lower, upper;
            mixtureTemperatureBounds(view, ctl, lower, upper);
            if (root.high < lower || root.high > upper) return;
            for (int k = 0; k < Ns; ++k)
            {
                const auto& sp = view.species[k];
                if (sp.model == SpeciesThermoModel::NASA7
                    && (root.high > sp.midTemperature) != (temperature > sp.midTemperature)) return;
            }
            // A failed trial must leave both the accepted state and diagnostics intact.
            auto trialView = view;
            trialView.diagnostics = nullptr;
            Real actualEnergy;
            if (evaluateMixtureEnergy(masses, root.high, trialView, actualEnergy, capacity)
                    != ThermoStatus::Success || !(capacity > 0)
                || ::fabs(actualEnergy-energy) > ctl.absoluteEnergyTolerance
                    + ctl.relativeEnergyTolerance*::fabs(energy)) return;
        }
        const Real p = root.times(gasConstantDensity).high;
        const Real R = gasConstantDensity.high/density;
        const Real specificCp = (capacity + gasConstantDensity.high)/density;
        if (!gasFinite(p) || !(p > 0) || !gasFinite(specificCp) || !(specificCp > R)) return;
        temperature = root.high;
        pressure = Primitive(p);
        cp = Primitive(specificCp);
        gasConstant = Primitive(R);
    }
};

} // namespace ugkwp

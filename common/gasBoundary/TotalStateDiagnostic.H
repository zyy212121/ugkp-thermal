#pragma once
#include "Diagnostics.H"
#include "gasBoundary/Definition.H"

namespace ugkp { namespace boundary {

template<class Real, class Primitive>
UGKP_RESIDENT_BOUNDARY_HD inline void reportInvalidTotalState(
    diagnostics::DeviceContext* diagnosticsContext, int face, Real gasConstant,
    const Primitive& state)
{
    using namespace diagnostics;
    const auto fail = [&](Code code, double value, unsigned quantity, int component = -1) {
        if (!std::isfinite(value)) code = Code::NonFinite;
        recordFatal(diagnosticsContext, makeRecord(code, 2675, 26, 0, EntityKind::Face,
            face, component, value, 0, 0, quantity));
    };
    if (!std::isfinite(gasConstant) || gasConstant <= 0) {
        fail(gasConstant == 0 ? Code::ZeroDenominator : Code::InvalidPhysicalState,
            gasConstant, Quantity::Denominator);
    } else if (!std::isfinite(state.ux)) {
        fail(Code::NonFinite, state.ux, Quantity::Velocity, 0);
    } else if (!std::isfinite(state.uy)) {
        fail(Code::NonFinite, state.uy, Quantity::Velocity, 1);
    } else if (!std::isfinite(state.uz)) {
        fail(Code::NonFinite, state.uz, Quantity::Velocity, 2);
    } else if (!std::isfinite(state.T) || state.T <= 0) {
        fail(Code::NegativeTemperature, state.T, Quantity::Temperature);
    } else if (!std::isfinite(state.p) || state.p <= 0) {
        fail(Code::InvalidPhysicalState, state.p, Quantity::Pressure);
    } else {
        fail(Code::InvalidPhysicalState, state.rho, Quantity::Density);
    }
}

}}

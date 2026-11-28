#include "gasBoundary/Evaluate.H"
#include "gasBoundary/TotalStateDiagnostic.H"
#include <cassert>
#include <cmath>
#include <limits>

namespace boundary = ugkp::boundary;
namespace diag = ugkp::diagnostics;
#ifdef BOUNDARY_TEST_FP32
using Real = float;
using State = boundary::PrimitiveT<Real>;
#else
using Real = double;
using State = boundary::Primitive;
#endif

int main()
{
    const Real gasConstant = 287;
    const Real gamma = Real(1.2);
    const Real cp = gamma * gasConstant / (gamma - 1);
    Real values[boundary::Components]{};
    values[boundary::Pressure] = 4000000;
    values[boundary::Temperature] = 3500;
    boundary::Face face;
    face.pMode = face.tMode = int(boundary::Scalar::Fixed);
    face.pressureGamma = face.temperatureGamma = gamma;
    face.compressiblePressure = 1;
    State owner{4, -1000, 0, 0, 3000000, 3100}, result{};
    auto evaluate = [&]() {
        return boundary::totalState(face, values, owner, gasConstant,
            Real(1), Real(0), Real(0), Real(0), result);
    };
    assert(evaluate());
    assert(result.p == values[boundary::Pressure] && result.T == values[boundary::Temperature]);
    face.pMode = face.tMode = int(boundary::Scalar::Total);
    assert(evaluate());
    const Real recoveredT0 = result.T + result.ux * result.ux / (2 * cp);
    assert(std::abs(recoveredT0 / values[boundary::Temperature] - 1) < 2e-6);
    const Real recoveredP0 = result.p * std::pow(recoveredT0 / result.T, gamma / (gamma - 1));
    assert(std::abs(recoveredP0 / values[boundary::Pressure] - 1) < 2e-6);

    diag::DeviceContext context{};
    owner.ux = -4000;
    assert(!evaluate());
    assert(std::isfinite(result.T) && result.T < 0);
    boundary::reportInvalidTotalState(&context, 8, gasConstant, result);
    const auto negative = context.firstFatal;
    assert(negative.code == diag::Code::NegativeTemperature && negative.quantityId == diag::Quantity::Temperature);
    assert(negative.sourceSiteId == 2675 && negative.entityIndex == 8 && negative.observed == result.T);

    context = {};
    owner.ux = std::numeric_limits<Real>::quiet_NaN();
    assert(!evaluate());
    boundary::reportInvalidTotalState(&context, 8, gasConstant, result);
    const auto nonfinite = context.firstFatal;
    assert(nonfinite.code == diag::Code::NonFinite && nonfinite.quantityId == diag::Quantity::Velocity);
    assert(nonfinite.component == 0 && std::isnan(nonfinite.observed));

    context = {};
    owner.ux = -1000;
    face.pMode = face.tMode = int(boundary::Scalar::Fixed);
    values[boundary::Pressure] = std::numeric_limits<Real>::max();
    values[boundary::Temperature] = Real(0.0001);
    assert(!evaluate() && !std::isfinite(result.rho));
    boundary::reportInvalidTotalState(&context, 8, gasConstant, result);
    assert(context.firstFatal.code == diag::Code::NonFinite && context.firstFatal.quantityId == diag::Quantity::Density);
}

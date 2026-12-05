#include "wall/FiniteWallContactImpact.H"

#include <cmath>
#include <cstdio>

using namespace Foam::gpuThermal;

// Bisect the energy derivative independently of the impact solver. Both senses
// of the equilibrium-to-critical area difference occur at valid contact angles.
static bool checkPeak(const double angleDegrees, const bool expands)
{
    const GpuReal temperature = GPU_R(2383.15);
    const GpuReal cosine = static_cast<GpuReal>(std::cos(angleDegrees*std::acos(-1.0)/180.0));
    const auto liquid = liquidAluminaProperties(temperature);
    const GpuReal diameter = liquid.viscosityPaS*liquid.viscosityPaS
        /(GPU_R(0.02)*GPU_R(0.02)*liquid.densityKgM3*liquid.surfaceTensionNM);
    const auto impact = [&](const GpuReal speed)
    {
        return evaluateFiniteWallContactImpact(temperature, diameter, speed, cosine, true);
    };
    const auto rest = impact(GPU_R(0));
    const double v = rest.ohnesorge/std::pow(0.61, 6);
    const double s = 3.0*(1.0 - cosine);
    double lower = 0.0;
    double upper = 1.0;
    for (int i = 0; i < 64; ++i)
    {
        const double b = 0.5*(lower + upper);
        if (3.0*v*std::pow(b, 7) + s*b*b*b > 4.0) upper = b;
        else lower = b;
    }
    const double b = 0.5*(lower + upper);
    const double criticalWe = v*std::pow(b, 6) + s*b*b + 8.0/b - 12.0 - 23.3*rest.ohnesorge;
    if (!(criticalWe > 0.0) || !rest.valid) return false;
    const double criticalSpeed = std::sqrt(criticalWe*liquid.surfaceTensionNM/(liquid.densityKgM3*diameter));
    const double criticalArea = (finiteContactPi/GPU_R(4))*diameter*diameter*b*b;
    const auto cap = evaluateCapillaryDetachmentState(temperature, diameter, GPU_R(1), cosine);
    if (rest.maximumAreaM2 != cap.equilibriumContactAreaM2
        || expands != (criticalArea > rest.maximumAreaM2)) return false;

    const double relativeSpeeds[] = {0.25, 0.5, 0.99999, 1.00001, 2.0};
    for (const double relativeSpeed : relativeSpeeds)
    {
        const auto result = impact(static_cast<GpuReal>(relativeSpeed*criticalSpeed));
        if (!result.valid) return false;
        const auto root = correctedMaximumSpreadFactor(result.weber, result.ohnesorge, cosine);
        if (relativeSpeed < 1.0)
        {
            const double expected = rest.maximumAreaM2 + (criticalArea - rest.maximumAreaM2)
                *std::sqrt(result.weber/criticalWe);
            if (root != GPU_R(0) || std::abs(result.maximumAreaM2 - expected) > 1e-6*criticalArea)
                return false;
        }
        else if (!(root > GPU_R(0)) || result.betaMax != root) return false;
    }
    return true;
}

int main()
{
    if (checkPeak(145.0, true) && checkPeak(116.9, false)) return 0;
    std::fputs("coldWall1D maximum footprint failed at the positive-root boundary\n", stderr);
    return 1;
}

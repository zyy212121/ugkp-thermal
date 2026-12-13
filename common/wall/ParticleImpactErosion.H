#pragma once
#include <cmath>
#include <cstdint>

namespace ugkp { namespace thermal {

enum class ParticleErosionModel : std::uint64_t { cuttingDeformation, Oka };

// Mass of substrate lost per unit incident particle mass at normal incidence.
// SI units except hardness, expressed numerically in GPa in Oka's angle law.
struct ParticleErosionLaw
{
    double referenceYield=0, referenceSpeed=104, referenceDiameter=326e-6;
    double velocityExponent=2.35, diameterExponent=0.19;
    // Oka parameters are used only for the explicit Oka model.
    double hardnessGPa=1.8, angleExponent1=0.8, angleExponent2=1.3;
    ParticleErosionModel model=ParticleErosionModel::cuttingDeformation;
    // Numerical starting values for ductile targets. Calibrate for the pair.
    double cuttingVelocityExponent=2.0, yieldRatio30=2.5;
};

// The tracking plane normal points out of the fluid. Only a positive closing
// speed corresponds to incident material. Parcel mass includes multiplicity.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double particleImpactErosionMass
(
    const ParticleErosionLaw& law, double parcelMass, double diameter,
    double speedSquared, double approachSpeed
)
{
    if (approachSpeed <= 0 || speedSquared <= 0 || law.referenceYield == 0) return 0;
    const double speed = std::sqrt(speedSquared);
    const double sine = std::fmin(1.0, approachSpeed/speed);
    if (law.model == ParticleErosionModel::cuttingDeformation)
    {
        // Normalized two-term wear law (US Bureau of Mines, Erosive Wear of
        // Potential Valve Materials, eq. 4, q0=0). The normal angular weight
        // is sin^2. The cutting weight sqrt(sin)*cos^(3/2) peaks at 30 deg.
        // Scale it so E(30)/E(90)=yieldRatio30 at the reference speed.
        constexpr double invPeak = 1.754765350603323; // 1 / sqrt(0.5 * cos(30 deg)^3)
        const double normal = sine*sine;
        const double cosine = std::sqrt(1.0-normal);
        const double cutting = (law.yieldRatio30-0.25)*invPeak
            *cosine*std::sqrt(sine*cosine);
        const double u = speed/law.referenceSpeed;
        const double cutSpeed = law.cuttingVelocityExponent == 2.0
            ? u*u : std::pow(u,law.cuttingVelocityExponent);
        return parcelMass*law.referenceYield
            *(normal*std::pow(u,law.velocityExponent) + cutting*cutSpeed)
            *std::pow(diameter/law.referenceDiameter,law.diameterExponent);
    }
    const double angular = std::pow(sine,law.angleExponent1)
        *std::pow(1.0+law.hardnessGPa*(1.0-sine),law.angleExponent2);
    return parcelMass*law.referenceYield*angular
        *std::pow(speed/law.referenceSpeed,law.velocityExponent)
        *std::pow(diameter/law.referenceDiameter,law.diameterExponent);
}

}}

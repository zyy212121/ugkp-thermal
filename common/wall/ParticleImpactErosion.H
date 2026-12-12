#pragma once
#include <cmath>

namespace ugkp { namespace thermal {

// Mass of substrate lost per unit incident particle mass at normal incidence.
// SI units except hardness, expressed numerically in GPa in Oka's angle law.
struct ParticleErosionLaw
{
    double referenceYield=0, referenceSpeed=104, referenceDiameter=326e-6;
    double velocityExponent=2.35, diameterExponent=0.19;
    double hardnessGPa=1.8, angleExponent1=0.8, angleExponent2=1.3;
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
    const double angular = std::pow(sine,law.angleExponent1)
        *std::pow(1.0+law.hardnessGPa*(1.0-sine),law.angleExponent2);
    return parcelMass*law.referenceYield*angular
        *std::pow(speed/law.referenceSpeed,law.velocityExponent)
        *std::pow(diameter/law.referenceDiameter,law.diameterExponent);
}

}}

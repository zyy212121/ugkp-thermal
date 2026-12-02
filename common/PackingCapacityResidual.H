#pragma once
#include <cmath>

// The pressure source is (predictedMass - rhoSolid*V*packingFraction)/dt^2.
// Normalize before the products so close positive capacities retain their
// sign even when the raw product would overflow or underflow.
__host__ __device__ inline double packingCapacityResidual(double mass, double rho,
    double volume, double fraction, bool& excess)
{
    int er,ev,ef,em;
    const double r=frexp(rho,&er),v=frexp(volume,&ev),f=frexp(fraction,&ef);
    frexp(mass,&em);
    const int ec=er+ev+ef;
    const int scale=mass>0 && em>ec ? em : ec;
    const double normalizedMass=ldexp(mass,-scale);
    const double scaledFraction=ldexp(f,ec-scale);
    const double rv=r*v;
    const double rvLow=fma(r,v,-rv);
    const double leading=fma(-rv,scaledFraction,normalizedMass);
    const double difference=fma(-rvLow,scaledFraction,leading);
    excess=difference>0;
    return ldexp(difference,scale);
}

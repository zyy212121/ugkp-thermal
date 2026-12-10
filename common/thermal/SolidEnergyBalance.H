#pragma once
#include <type_traits>
#include "../gpu/CompensatedArithmetic.H"

#ifdef __CUDACC__
#define UGKP_ENERGY_HD __host__ __device__
#else
#define UGKP_ENERGY_HD
#endif

namespace ugkp::thermal::energyBalance {

// Integrate the constitutive heat capacity over a temperature interval. A
// secant has unit weight; a quadrature rule supplies its sum and total weight.
// The result is per volume or per cell according to the supplied capacity.
template<class Real>
UGKP_ENERGY_HD inline Real storageChange(Real deltaT, Real weightedCapacity, Real weight=Real(1))
{
    return (deltaT/weight)*weightedCapacity;
}

template<class Real>
UGKP_ENERGY_HD inline gpu::CompensatedValue<Real> storageChange(gpu::CompensatedValue<Real> deltaT,
    Real weightedCapacity, Real weight=Real(1))
{
    gpu::CompensatedValue<Real> energy;
    energy.addProduct(weightedCapacity/weight,deltaT);
    return energy;
}

// Storage, supplied energy, and net inward face heat are extensive and in J.
// Keep the caller's accumulator, including its precision and compensation.
template<class Amount, class Scalar>
UGKP_ENERGY_HD inline void addProduct(Amount& sum, Scalar quantity, Scalar perUnit)
{
    if constexpr (std::is_arithmetic_v<Amount>) sum += quantity * perUnit;
    else sum.product(quantity, perUnit);
}

template<class Amount, class Scalar>
UGKP_ENERGY_HD inline void addOutwardFlux(Amount& inwardHeat, Scalar interval, Scalar outwardPower)
{
    addProduct(inwardHeat, -interval, outwardPower);
}

// A face power is outward for its owner. Boundary laws can supply a face's
// integrated heat directly or account separately for external heat.
template<class Real, class Sign, class Powers, class FaceHeat>
UGKP_ENERGY_HD inline Real cellInwardHeat(int first, int last, const int* faces,
    const Sign* signs, const Powers& powers, Real interval, FaceHeat faceHeat)
{
    Real heat=0;
    for(int i=first;i<last;++i){
        const int face=faces[i];
        const Real outward=Real(signs[i])*powers[face];
        heat+=faceHeat(face,-interval*outward);
    }
    return heat;
}

template<class Real>
UGKP_ENERGY_HD inline gpu::CompensatedValue<Real> residual(gpu::CompensatedValue<Real> storage,
    gpu::CompensatedValue<Real> supplied,gpu::CompensatedValue<Real> inwardHeat)
{
    return storage.minus(supplied).minus(inwardHeat);
}

template<class Amount>
UGKP_ENERGY_HD inline Amount residual(Amount storage, const Amount& supplied, const Amount& inwardHeat)
{
    if constexpr (std::is_arithmetic_v<Amount>) {
        return (storage - supplied) - inwardHeat;
    } else {
        storage.merge(supplied.negated());
        storage.merge(inwardHeat.negated());
        return storage;
    }
}

}
#undef UGKP_ENERGY_HD

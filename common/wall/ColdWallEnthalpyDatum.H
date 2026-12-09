#pragma once

#if defined(__CUDACC__)
#define UGKP_COLD_DATUM_HD __host__ __device__
#else
#define UGKP_COLD_DATUM_HD
#endif

namespace ugkp {

// The datum is advected with the parcel. It belongs to the energy inventory,
// never to the argument of a temperature inversion or to a heat flux.
template<class Real>
UGKP_COLD_DATUM_HD inline Real transferCaloricDatum
(
    Real datum, Real sourceEnthalpy, Real destinationEnthalpy, Real suppliedHeat
)
{
    return datum + ((sourceEnthalpy - destinationEnthalpy) + suppliedHeat);
}

}
#undef UGKP_COLD_DATUM_HD

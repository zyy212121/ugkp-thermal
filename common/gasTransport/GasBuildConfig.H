#ifndef UGKWP_GAS_BUILD_CONFIG_H
#define UGKWP_GAS_BUILD_CONFIG_H


#ifndef UGKWP_GAS_SPECIES
#define UGKWP_GAS_SPECIES 2
#endif
namespace ugkwp
{
static constexpr int compiledGasSpecies = UGKWP_GAS_SPECIES;
static_assert(compiledGasSpecies>0,"UGKWP_GAS_SPECIES must be a positive species count");
}
#endif

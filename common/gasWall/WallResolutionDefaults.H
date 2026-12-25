#pragma once
#include "../PrecisionBuild.H"
#include <cfloat>
namespace ugkwp { namespace gaswall {

inline constexpr int defaultWallNodes=8;
inline constexpr double defaultWallStretch=3.0;
inline constexpr double defaultWallRelativeTolerance=ugkp::precision::compiledBits==32 ? 5e-2 : 1e-8;
inline constexpr double defaultWallAbsoluteTolerance=ugkp::precision::compiledBits==32 ? 8.0*FLT_EPSILON : 1e-10;
}}

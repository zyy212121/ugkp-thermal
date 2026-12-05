#pragma once
#include "PrecisionBuild.H"
#include <climits>

static_assert(sizeof(GpuReal)*CHAR_BIT == ugkp::precision::compiledBits,
    "GpuReal width disagrees with the selected build precision");

// The precision-specific header selects GpuReal before importing these aliases.
// Time and particle tracking coordinates keep binary64 in both builds.
// Stored field energy and the wall heat ledger follow the field precision.
using GpuTime = double;
using GpuGeometry = double;
using GpuEnergy = GpuReal;
using GpuWallEnergy = GpuReal;
static_assert(sizeof(GpuTime) == 8 && sizeof(GpuGeometry) == 8,
    "Time and tracking geometry require binary64 storage");

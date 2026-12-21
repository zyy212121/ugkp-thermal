#pragma once
#include "GpuHardwareReductionTile.cuh"

enum class CsrReductionTaskSource : int
{
    fullIndexed = 0,
    splitBaseDirect = 1,
    splitLogical = 3
};

struct CsrReductionTask
{
    int cell;
    ReductionTileRange range;
    CsrReductionTaskSource source;
};

struct PackingTileTask
{
    int workIndex;
    ReductionTileRange range;
    int orientedPlane;
};

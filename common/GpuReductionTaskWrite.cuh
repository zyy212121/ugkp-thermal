#pragma once

__device__ __forceinline__ void writeCsrReductionTask
(
    DeviceState& s, int task, int cell, ReductionTileRange range, CsrReductionTaskSource source
)
{
    if (task < 0) asm("trap;");
    s.csrReductionTasks[task] = {cell, range, source};
}

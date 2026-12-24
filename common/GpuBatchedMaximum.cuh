#pragma once
#include "gpu/MaximumReduction.cuh"
#include "gpu/WorkPlan.H"
#include "GpuPrecisionTypes.H"

namespace ugkwp {

inline int componentMaximumParts(int count)
{
    return ugkp::gpu::maximumParts(count,ugkp::gpu::workPlan().reductionBlockThreads);
}
inline cudaError_t batchedComponentMaximum(const GpuReal* values,int count,int components,
    GpuReal* workspace,cudaStream_t stream)
{
    const int block=ugkp::gpu::workPlan().reductionBlockThreads;
    return ugkp::gpu::reduceMaximum(values,count,components,block,
        componentMaximumParts(count),workspace,stream);
}

} // namespace ugkwp

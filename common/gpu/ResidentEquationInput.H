#pragma once
#include "../GpuPrecisionTypes.H"
namespace ugkp::gpu {
struct ResidentEquationInput {
    const GpuReal* completeRhs=nullptr;
    GpuReal* rowAbsoluteSum=nullptr;
};
}

#pragma once

template<class DragModel>
__device__ GPU_OPERATOR_REAL dragInverseTimeDevice
(
    const DeviceState& s,
    const int c,
    const GPU_OPERATOR_REAL gasDensity,
    const GPU_OPERATOR_REAL gasVolumeFraction,
    const GPU_OPERATOR_REAL diameter,
    const GPU_OPERATOR_REAL relativeSpeed,
    const DragModel& model
)
{
    const ugkwpGpuDrag::ThermalDragInput input
    {
        gasDensity,
        gasVolumeFraction,
        s.couplingTransport[c].viscosity,
        s.rhoSolid,
        diameter,
        relativeSpeed
    };
    return model.inverseRelaxationTime(input);
}

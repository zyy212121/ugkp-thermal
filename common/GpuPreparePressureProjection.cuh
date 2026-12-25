#pragma once
#include "GpuPressureCellTraversal.cuh"

__device__ PressureProjectionCell preparePressureProjectionCell
(DeviceState& s, const int c, const PressureTime kickDt, const bool publish)
{
    PressureReal scaledDelta[4];
    pressureDeltaFromLimitedFaces(s,c,kickDt,scaledDelta);
    PressureParameters q{};
    makePressureParameters(s,c,scaledDelta,q);
    if (!q.active) return {};
    PressureProjectionCell projection{q.ux0,q.uy0,q.uz0,q.ux1,q.uy1,q.uz1,
        q.theta1,q.thermalScale,q.thetaScale,true,q.resolved};
    if (!publish) return projection;

    const PressureReal rhoP=clampMin(finiteOr(s.momRhoP[c],PressureReal(0)),PressureReal(0));
    publishPressureCellState(s,c,rhoP,q.px1,q.py1,q.pz1,q.e1,q.theta1);
    if (!s.csrCellLocalPathEnabled)
    {
        const PressureReal ax1 = finiteOr(q.px1, PressureReal(0));
        const PressureReal ay1 = finiteOr(q.py1, PressureReal(0));
        const PressureReal az1 = finiteOr(q.pz1, PressureReal(0));
        const PressureReal ae1 = clampMin(finiteOr(q.e1, PressureReal(0)), PressureReal(0));
        const UnsortedPressureKinematics recovered = recoverUnsortedPressureKinematics
        (
            rhoP,ax1,ay1,az1,ae1,scaledDelta[0],scaledDelta[1],
            scaledDelta[2],scaledDelta[3],s.thetaMin
        );
        projection =
        {
            recovered.ux0,recovered.uy0,recovered.uz0,
            recovered.ux1,recovered.uy1,recovered.uz1,
            recovered.theta1,recovered.thermalScale,recovered.thetaScale,
            true,recovered.resolved
        };
    }
    return projection;
}

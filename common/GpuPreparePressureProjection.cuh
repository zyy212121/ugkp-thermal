#pragma once

__device__ PressureProjectionCell preparePressureProjectionCell
(DeviceState& s, const int c, const PressureTime kickDt)
{
    PressureProjectionCell projection{};
    PressureReal scaledDelta[4];

    accumulatePressureFaceDelta(s,c,kickDt,
        scaledDelta[0],scaledDelta[1],scaledDelta[2],scaledDelta[3]);
        s.pressureDeltaMomX[c] = scaledDelta[0];
        s.pressureDeltaMomY[c] = scaledDelta[1];
        s.pressureDeltaMomZ[c] = scaledDelta[2];
        s.pressureDeltaEnergy[c] = scaledDelta[3];



    projection.active = false;
    const PressureReal rhoP = clampMin(finiteOr(s.momRhoP[c], PressureReal(0)), PressureReal(0));
    if (rhoP <= s.epsSMin*s.rhoSolid)
    {
        return projection;
    }
    const PressureReal px0 = finiteOr(s.momRhoUPx[c], PressureReal(0));
    const PressureReal py0 = finiteOr(s.momRhoUPy[c], PressureReal(0));
    const PressureReal pz0 = finiteOr(s.momRhoUPz[c], PressureReal(0));
    const PressureReal e0 = clampMin(finiteOr(s.momRhoEP[c], PressureReal(0)), PressureReal(0));
    const PressureReal px1 = px0 + scaledDelta[0];
    const PressureReal py1 = py0 + scaledDelta[1];
    const PressureReal pz1 = pz0 + scaledDelta[2];
    const PressureReal e1 = e0 + scaledDelta[3];
    const PressureReal ux0 = px0/rhoP;
    const PressureReal uy0 = py0/rhoP;
    const PressureReal uz0 = pz0/rhoP;
    const PressureReal ux1 = px1/rhoP;
    const PressureReal uy1 = py1/rhoP;
    const PressureReal uz1 = pz1/rhoP;
    const PressureReal theta0 =
        clampMin(pressureKickInternalEnergy(rhoP, px0, py0, pz0, e0)/(PressureReal(1.5)*rhoP), PressureReal(0));
    const PressureReal theta1 =
        clampMin(pressureKickInternalEnergy(rhoP, px1, py1, pz1, e1)/(PressureReal(1.5)*rhoP), PressureReal(0));
    const bool resolved = theta0 > PressureReal(10)*s.thetaMin;
    const PressureReal thermalScale =
        resolved ? sqrt(clampMin(theta1/theta0, PressureReal(0))) : PressureReal(0);
    const PressureReal thetaScale = resolved ? thermalScale*thermalScale : PressureReal(0);


    projection =
        {ux0, uy0, uz0, ux1, uy1, uz1, theta1, thermalScale, thetaScale, true, resolved};

    publishPressureCellState(s,c,rhoP,px1,py1,pz1,e1,theta1);




    if (!s.csrCellLocalPathEnabled)
    {
        const PressureReal ax1 = finiteOr(px1, PressureReal(0));
        const PressureReal ay1 = finiteOr(py1, PressureReal(0));
        const PressureReal az1 = finiteOr(pz1, PressureReal(0));
        const PressureReal ae1 = clampMin(finiteOr(e1, PressureReal(0)), PressureReal(0));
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

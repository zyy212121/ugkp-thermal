#pragma once
#include "wall/ParticleWallFaceInteraction.H"
#include "wall/GpuColdWall1DHandles.cuh"
#include "GpuParticleFlightBudget.cuh"
#include "GpuOperatorContract.cuh"

template<bool Preview>
__device__ int leaveParticleDomain(DeviceState& s, const int i)
{
    if constexpr (!Preview)
    {
        s.pStatus[i] = 0;
        Foam::gpuWall::releaseColdWall1DHandle(s, i);
    }
    return -1;
}

template<bool SommerfeldEnabled = true, bool Preview = false>
__device__ int trackOneParticleLocalFaceWalk(DeviceState& s, const int i, const GPU_OPERATOR_TIME dt)
{
    if (i >= s.particleCapacity || s.pStatus[i] == 0)
    {
        return -1;
    }

    int c = s.pCellId[i];
    if (c < 0 || c >= s.nCells)
    {
        return leaveParticleDomain<Preview>(s, i);
    }

#if GPU_OPERATOR_THERMAL
    if (s.pStuck[i] != 0)
    {
        if constexpr (Preview) return c;
        s.pux[i] = GPU_OPERATOR_G(0.0);
        s.puy[i] = GPU_OPERATOR_G(0.0);
        s.puz[i] = GPU_OPERATOR_G(0.0);
        if (s.pStuck[i] == Foam::gpuThermal::particleWallDeposited)
        {
            s.puxOld[i] = GPU_OPERATOR_G(0.0);
            s.puyOld[i] = GPU_OPERATOR_G(0.0);
            s.puzOld[i] = GPU_OPERATOR_G(0.0);
        }
        return c;
    }

#endif
    GPU_OPERATOR_GEOMETRY x = s.px[i];
    GPU_OPERATOR_GEOMETRY y = s.py[i];
    GPU_OPERATOR_GEOMETRY z = s.pz[i];
    GPU_OPERATOR_GEOMETRY vxStep = GPU_OPERATOR_G(0.5)*(s.puxOld[i] + s.pux[i]);
    GPU_OPERATOR_GEOMETRY vyStep = GPU_OPERATOR_G(0.5)*(s.puyOld[i] + s.puy[i]);
    GPU_OPERATOR_GEOMETRY vzStep = GPU_OPERATOR_G(0.5)*(s.puzOld[i] + s.puz[i]);
    GPU_OPERATOR_TIME remainingDt = dt;
    bool firstSegment = true;
    bool endpointInside = false;
    GPU_OPERATOR_TIME batchStart = remainingDt;
    int hopsLeft = s.maxFaceWalkHops;
    while (remainingDt > GPU_OPERATOR_G(0.0))
    {
        if (hopsLeft <= 0)
        {
            if (!continueParticleFlight<Preview>(s, i, c, remainingDt, batchStart))
                return c;
            batchStart = remainingDt;
            hopsLeft = s.maxFaceWalkHops;
        }
        --hopsLeft;
        const GPU_OPERATOR_GEOMETRY x1 = x + vxStep*remainingDt;
        const GPU_OPERATOR_GEOMETRY y1 = y + vyStep*remainingDt;
        const GPU_OPERATOR_GEOMETRY z1 = z + vzStep*remainingDt;
        if constexpr (!Preview)
        {
            endpointInside = firstSegment && s.pStatus[i] == 1 && s.reception.next
                && s.reception.next[i] == ugkp::PackingReception::insideDonor;
        }
        int plane = -1;
        GPU_OPERATOR_GEOMETRY hitT = GPU_OPERATOR_G(1.0);
        endpointInside = endpointInside || segmentEndpointInside
        (
            s, c, x, y, z, x1, y1, z1, plane, hitT
        );
        if (endpointInside)
        {
            if constexpr (Preview)
                return firstSegment ? ugkp::PackingReception::insideDonor : c;
            x = x1;
            y = y1;
            z = z1;
            remainingDt = GPU_OPERATOR_G(0.0);
            break;
        }

        firstSegment = false;
        if (plane < 0)
        {
            return leaveParticleDomain<Preview>(s, i);
        }

        const int kind = s.cellFaceKind[plane];
        const int next = s.cellFaceNeighbor[plane];
        const GPU_OPERATOR_GEOMETRY xHit = x + hitT*(x1 - x);
        const GPU_OPERATOR_GEOMETRY yHit = y + hitT*(y1 - y);
        const GPU_OPERATOR_GEOMETRY zHit = z + hitT*(z1 - z);
        remainingDt *= clampRange(GPU_OPERATOR_G(1.0) - hitT, GPU_OPERATOR_G(0.0), GPU_OPERATOR_G(1.0));
        if constexpr (!Preview)
        {
            if ((kind==0 || kind==ParticleFaceKinds::periodic) && next>=0 && next<s.nCells
                && s.reception.next && s.reception.next[i]==ugkp::PackingReception::denied)
            {
                if (pointInsideCell(s,c,xHit,yHit,zHit))
                {
                    x=xHit; y=yHit; z=zHit;
                }
                else if (!pointInsideCell(s,c,x,y,z))
                {
                    // The legal part of a blocked flight belongs to its donor.
                    // Preserve the parcel even if the saved point was on an edge.
                    x=s.Cx[c]; y=s.Cy[c]; z=s.Cz[c];
                    if (!pointInsideCell(s,c,x,y,z))
                    {
                        using namespace ugkp::diagnostics;
                        recordFatal(s.diagnostics,makeRecord(Code::TrajectoryStalled,39612,39,0,
                            EntityKind::Particle,i,c,remainingDt,dt));
                        return c;
                    }
                }
                // Each successful branch above checked this exact donor point.
                endpointInside = true;
                remainingDt=0;
                break;
            }
        }
        if (kind == 0 && next >= 0 && next < s.nCells)
        {
            c = next;
            x = xHit;
            y = yHit;
            z = zHit;
        }
        else if (kind == ParticleFaceKinds::periodic && next >= 0 && next < s.nCells)
        {
            const int faceI = s.cellFaceId[plane];
            if (!isPeriodicFace(s, faceI))
            {
                return leaveParticleDomain<Preview>(s, i);
            }
            const GPU_OPERATOR_GEOMETRY eps =
                GPU_OPERATOR_G(1.0e-9)*clampMin(s.cellLength[next], GPU_OPERATOR_G(1.0e-12));
            c = next;
            x = ugkp::particleTracking::periodicCoordinate(xHit, s.facePeriodicDx[faceI], eps, s.planeNx[plane]);
            y = ugkp::particleTracking::periodicCoordinate(yHit, s.facePeriodicDy[faceI], eps, s.planeNy[plane]);
            z = ugkp::particleTracking::periodicCoordinate(zHit, s.facePeriodicDz[faceI], eps, s.planeNz[plane]);
        }
        else if (kind == 1 || kind == 2)
        {
            const GPU_OPERATOR_GEOMETRY nx = s.planeNx[plane];
            const GPU_OPERATOR_GEOMETRY ny = s.planeNy[plane];
            const GPU_OPERATOR_GEOMETRY nz = s.planeNz[plane];
            const GPU_OPERATOR_GEOMETRY un = s.pux[i]*nx + s.puy[i]*ny + s.puz[i]*nz;
            const GPU_OPERATOR_GEOMETRY unStep = vxStep*nx + vyStep*ny + vzStep*nz;
            const GPU_OPERATOR_GEOMETRY restitution = s.cellFaceRestitution[plane];
            if constexpr (!Preview)
            {
                s.pux[i] -= (GPU_OPERATOR_G(1.0) + restitution)*un*nx;
                s.puy[i] -= (GPU_OPERATOR_G(1.0) + restitution)*un*ny;
                s.puz[i] -= (GPU_OPERATOR_G(1.0) + restitution)*un*nz;
            }
            vxStep -= (GPU_OPERATOR_G(1.0) + restitution)*unStep*nx;
            vyStep -= (GPU_OPERATOR_G(1.0) + restitution)*unStep*ny;
            vzStep -= (GPU_OPERATOR_G(1.0) + restitution)*unStep*nz;

            const GPU_OPERATOR_GEOMETRY eps = GPU_OPERATOR_G(1.0e-9)*clampMin(s.cellLength[c], GPU_OPERATOR_G(1.0e-12));
            x = ugkp::particleTracking::reflectedCoordinate(xHit, eps, nx);
            y = ugkp::particleTracking::reflectedCoordinate(yHit, eps, ny);
            z = ugkp::particleTracking::reflectedCoordinate(zHit, eps, nz);
        }
#if GPU_OPERATOR_THERMAL
        else if (kind == ParticleFaceKinds::contact)
        {
            // Thermal contact terminates this flight in its current cell.
            if constexpr (Preview) return c;
            const GPU_OPERATOR_GEOMETRY nx = s.planeNx[plane];
            const GPU_OPERATOR_GEOMETRY ny = s.planeNy[plane];
            const GPU_OPERATOR_GEOMETRY nz = s.planeNz[plane];
            const int globalFaceId = s.cellFaceId[plane];
            if
            (
                globalFaceId < 0
             || globalFaceId >= s.nFaces
            )
            {
                asm("trap;");
            }
            const ugkwp::ParticleMaterial particle{s.rhoSolid};
            const bool solidImpact = s.pT[i] <= particle.caloric.solidus();
            const GPU_OPERATOR_GEOMETRY un =
                vxStep*nx + vyStep*ny + vzStep*nz;
            const GPU_OPERATOR_GEOMETRY eps = GPU_OPERATOR_G(1.0e-9)*clampMin(s.cellLength[c], GPU_OPERATOR_G(1.0e-12));
            x = ugkp::particleTracking::reflectedCoordinate(xHit, eps, nx);
            y = ugkp::particleTracking::reflectedCoordinate(yHit, eps, ny);
            z = ugkp::particleTracking::reflectedCoordinate(zHit, eps, nz);
            const GPU_OPERATOR_GEOMETRY restitution = s.cellFaceRestitution[plane];
            const auto normalImpulse = (1 + restitution)*un;
            s.puxOld[i] = vxStep - normalImpulse*nx;
            s.puyOld[i] = vyStep - normalImpulse*ny;
            s.puzOld[i] = vzStep - normalImpulse*nz;
            const auto resumeReflectedFlight = [&]()
            {
                vxStep = s.pux[i] = s.puxOld[i];
                vyStep = s.puy[i] = s.puyOld[i];
                vzStep = s.puz[i] = s.puzOld[i];
            };
            if (solidImpact)
            {
                resumeReflectedFlight();
                continue;
            }
            const unsigned char wallInteractionType =
                particleWallFaceInteraction(s,globalFaceId);
            const GPU_OPERATOR_GEOMETRY normalSpeed = fabs
            (
                (vxStep - ugkwp::particleWallVelocityX(s,globalFaceId))*nx
              + (vyStep - ugkwp::particleWallVelocityY(s,globalFaceId))*ny
              + (vzStep - ugkwp::particleWallVelocityZ(s,globalFaceId))*nz
            );

            const bool coldWall1D =
                wallInteractionType == Foam::gpuThermal::particleWallSolidifyingDeposition;
            Foam::gpuThermal::ColdWallContactCooling<GpuReal> cooling;
            if (coldWall1D && s.particleWallHeatTransferEnabled != 0)
            {
                const auto& parameters = s.coldWallSolidificationParameters;
                const GpuReal wallEffusivity = ugkwp::particleWallEffusivity
                (
                    s, globalFaceId, s.particleWallEffusivityByFace != nullptr
                  ? s.particleWallEffusivityByFace[globalFaceId]
                  : sqrt
                    (
                        s.particleWallDensityKgM3*s.particleWallSpecificHeatJkgK
                       *s.particleWallConductivityWmK
                    )
                );
                cooling =
                {
                    static_cast<GpuReal>(ugkwp::particleWallTemperature(s, globalFaceId)),
                    wallEffusivity,
                    s.particleWallReflectionHeatTransferEfficiency
                   *s.particleWallContactAreaScale[globalFaceId],
                    parameters.interfaceResistanceM2KW,
                    parameters.meltingTemperatureK,
                    parameters.latentHeatJkg,
                    parameters.wallTransientResistance != 0
                };
            }
            const Foam::gpuThermal::FiniteWallContactImpact finiteImpact =
                Foam::gpuThermal::evaluateFiniteWallContactImpact
                (
                    particle,
                    s.pT[i],
                    s.pd[i],
                    normalSpeed,
                    s.particleWallContactAngleCosine,
                    coldWall1D, cooling
                );
            const auto contactDuration = GPU_CONTACT_DURATION(finiteImpact.contactDurationS);
            const double contactMaximumArea = double(finiteImpact.maximumAreaM2);
            const auto contactPeakFraction = GPU_CONTACT_PEAK(finiteImpact.peakTimeFraction);

            if (contactMaximumArea == 0)
            {
                resumeReflectedFlight();
                continue;
            }
            s.pux[i] = 0;
            s.puy[i] = 0;
            s.puz[i] = 0;
            s.pStuck[i] = Foam::gpuThermal::particleWallTransientRebound;
            if constexpr (SommerfeldEnabled)
            {
                if (wallInteractionType != Foam::gpuThermal::particleWallReboundContact)
                {
                    const auto impact = Foam::gpuThermal::evaluateSommerfeldImpact
                        (particle, s.pT[i], normalSpeed, s.pd[i], s.sommerfeldThreshold);
                    if (impact.deposit)
                        s.pStuck[i] = Foam::gpuThermal::particleWallTransientDeposit;
                }
            }
            s.pStuckFaceId[i] = globalFaceId;
            s.pTheta[i] = GPU_OPERATOR_G(0.0);
            GPU_RESET_CONTACT_AGE(s, i)
            s.pDepositionArea[i] = 0.0f;
            s.pContactDuration[i] =
                contactDuration;
            s.pContactMaximumArea[i] =
                contactMaximumArea;
            s.pContactPeakFraction[i] =
                contactPeakFraction;
            if (coldWall1D)
            {
                initialiseColdWallParticleState(s, i, s.pT[i]);
                clearColdWall2DParticleState(s, i);
            }
            else if
            (
                wallInteractionType
             == Foam::gpuThermal::particleWallColdWall2D
            )
            {
                clearColdWallParticleState(s, i);
                initialiseColdWall2DParticleState(s, i, s.pT[i]);
            }
            else
            {
                clearColdWallParticleState(s, i);
                clearColdWall2DParticleState(s, i);
            }
            remainingDt = GPU_OPERATOR_G(0.0);
            break;
        }
#endif
        else
        {
            return leaveParticleDomain<Preview>(s, i);
        }

        if (c < 0 || c >= s.nCells)
        {
            return leaveParticleDomain<Preview>(s, i);
        }
    }

    // A direct endpoint was already classified at the same geometry precision.
    // Wall contacts, vetoes and zero-duration flights still check their final point.
    if ((!endpointInside && !pointInsideCell(s, c, x, y, z)) || remainingDt > GPU_OPERATOR_G(0.0))
    {
        return leaveParticleDomain<Preview>(s, i);
    }
    if constexpr (!Preview)
    {
        s.px[i] = x;
        s.py[i] = y;
        s.pz[i] = z;
        s.pCellId[i] = c;
    }
    return c;
}

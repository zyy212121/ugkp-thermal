#pragma once
#include "wall/ParticleWallFaceInteraction.H"
#include "wall/GpuColdWall1DHandles.cuh"
#include "GpuParticleFlightBudget.cuh"
#include "GpuOperatorContract.cuh"
#if GPU_OPERATOR_THERMAL
#include "ParticleWallCoverage.H"
#include "wall/ParticleSpreadEligibility.H"
#include "wall/ParticleImpactErosion.H"

// Keep the nonlinear law outside the flight walk. A null ledger disables
// erosion without changing either the phase decision or the random stream.
template<class State>
__device__ __noinline__ void addAcceptedSolidImpact
(
    const State& s, int i, int face, double ux, double uy, double uz,
    double nx, double ny, double nz
)
{
    const double dm = ugkp::thermal::particleImpactErosionMass
    (
        s.particleSurface.erosion, s.pm[i], s.pd[i],
        ux*ux + uy*uy + uz*uz, ux*nx + uy*ny + uz*nz
    );
    if (dm != 0) atomicAdd(s.particleSurface.impactMass + face, dm);
}

template<class State>
__device__ __forceinline__ auto accountSolidImpact
(
    const State& s, int i, int face, double ux, double uy, double uz,
    double nx, double ny, double nz, int
) -> decltype((void)s.particleSurface.impactMass)
{
    if (s.particleSurface.impactMass)
        addAcceptedSolidImpact(s,i,face,ux,uy,uz,nx,ny,nz);
}

// Other thermal backends can track wall contacts without an erosion ledger.
template<class State>
__device__ __forceinline__ void accountSolidImpact
(
    const State&, int, int, double, double, double, double, double, double, long
) {}


__device__ __noinline__ int spreadMarkerAtCrossing
(
    const DeviceState& s, int i, int c, int marker,
    GPU_OPERATOR_GEOMETRY x, GPU_OPERATOR_GEOMETRY y, GPU_OPERATOR_GEOMETRY z
)
{
    const GpuReal reach = (GpuReal(ugkp::spreadLensRatio) - GpuReal(1))*GpuReal(0.5)*s.pd[i];
    const int begin = s.cellPlaneStart[c], end = begin + s.cellPlaneCount[c];
    for (int p = begin; p < end; ++p)
    {
        if (s.cellFaceKind[p] != ParticleFaceKinds::contact) continue;
        const int face = s.cellFaceId[p];
        if (-GpuReal(facePlaneDistance(s,p,x,y,z)) < reach && ugkp::sameSpreadWall(s,marker,face))
            return ugkp::spreadBlockedFace(face);
    }
    return ugkp::spreadEligibleFace;
}
#endif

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

template<bool Preview>
__device__ __noinline__ int invalidParticleFlight(DeviceState& s,int i,int c,int plane)
{
    if constexpr (!Preview)
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,39616,39,0,
            EntityKind::Particle,i,c,plane,s.pCellId[i]));
    }
    return -1;
}

// In a warped mesh the donor and receiver side planes may not join on
// the same edge. Recover an admissible entry point, not a wall impulse.
__device__ __noinline__ bool locateFlightEntry
(
    const DeviceState& s, int c, int plane, GPU_OPERATOR_GEOMETRY d,
    GPU_OPERATOR_GEOMETRY& x, GPU_OPERATOR_GEOMETRY& y, GPU_OPERATOR_GEOMETRY& z
)
{
    using G=GPU_OPERATOR_GEOMETRY;
    const G nx=s.planeNx[plane],ny=s.planeNy[plane],nz=s.planeNz[plane];
    const G tol=cellClassificationTolerance(s,c);
    const G offset=(d+tol)/(nx*nx+ny*ny+nz*nz);
    const G a=x-offset*nx,b=y-offset*ny,e=z-offset*nz;
    const G cx=s.Cx[c],cy=s.Cy[c],cz=s.Cz[c];
    G fraction=0;
    const int start=s.cellPlaneStart[c],end=start+s.cellPlaneCount[c];
    for (int k=start;k<end;++k)
    {
        const G gap=facePlaneDistance(s,k,a,b,e);
        if (gap<=0) continue;
        const G depth=-facePlaneDistance(s,k,cx,cy,cz);
        if (!(depth>0)) return false;
        fraction=fmax(fraction,fmin(G(1),(gap+tol)/(gap+depth)));
    }
    const G u=a+fraction*(cx-a),v=b+fraction*(cy-b),w=e+fraction*(cz-e);
    if (!(isfinite(u) && isfinite(v) && isfinite(w)) || !pointInsideCell(s,c,u,v,w)) return false;
    x=u; y=v; z=w;
    return true;
}

template<bool Preview = false>
__device__ int trackOneParticleLocalFaceWalk(DeviceState& s, const int i, const GPU_OPERATOR_TIME dt)
{
    if (i >= s.particleCapacity || s.pStatus[i] == 0)
    {
        return -1;
    }

    int c = s.pCellId[i];
    if (c < 0 || c >= s.nCells)
    {
        return invalidParticleFlight<Preview>(s,i,c,-1);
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

    unsigned long long wallRng = 0;
    bool wallRngLoaded = false;
    int spreadMarker = 0;
    const auto updateSpreadMarker = [&](int marker)
    {
        if constexpr (!Preview)
            if (marker != spreadMarker) s.pStuckFaceId[i] = marker;
        spreadMarker = marker;
    };
    if (!s.particleWallHeatTransferEnabled)
    {
        spreadMarker = s.pStuckFaceId[i];
        if (spreadMarker < ugkp::spreadEligibleFace)
            updateSpreadMarker(spreadMarkerAtCrossing(s,i,c,spreadMarker,s.px[i],s.py[i],s.pz[i]));
    }
#endif
    GPU_OPERATOR_GEOMETRY x = s.px[i];
    GPU_OPERATOR_GEOMETRY y = s.py[i];
    GPU_OPERATOR_GEOMETRY z = s.pz[i];
    const auto shift=particleFlightShift(s,i);
    bool shifted=shift.x!=0 || shift.y!=0 || shift.z!=0;
    GPU_OPERATOR_GEOMETRY vxStep = GPU_OPERATOR_G(0.5)*flightVelocitySum(s.puxOld[i],s.pux[i],shift.x);
    GPU_OPERATOR_GEOMETRY vyStep = GPU_OPERATOR_G(0.5)*flightVelocitySum(s.puyOld[i],s.puy[i],shift.y);
    GPU_OPERATOR_GEOMETRY vzStep = GPU_OPERATOR_G(0.5)*flightVelocitySum(s.puzOld[i],s.puz[i],shift.z);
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
            return invalidParticleFlight<Preview>(s,i,c,plane);
        }

        const int kind = s.cellFaceKind[plane];
        // Keep a straight flight through internal and translated periodic
        // faces. Recheck a boundary segment with the physical velocity
        // before any wall impulse, exit, or heat-transfer decision.
        if (shifted && kind!=0 && kind!=ParticleFaceKinds::periodic)
        {
            shifted=false;
            vxStep=GPU_OPERATOR_G(0.5)*(s.puxOld[i]+s.pux[i]);
            vyStep=GPU_OPERATOR_G(0.5)*(s.puyOld[i]+s.puy[i]);
            vzStep=GPU_OPERATOR_G(0.5)*(s.puzOld[i]+s.puz[i]);
            ++hopsLeft;
            continue;
        }
        if (hitT==0 || hitT==1)
        {
            const auto d=facePlaneDistance(s,plane,x,y,z);
            if (d>cellClassificationTolerance(s,c))
            {
                if (!locateFlightEntry(s,c,plane,d,x,y,z))
                    return invalidParticleFlight<Preview>(s,i,c,plane);
                // Repeat the same remaining physical time from the corrected
                // point. The ordinary no-progress guard still bounds retries.
                continue;
            }
        }
        const int next = s.cellFaceNeighbor[plane];
        const GPU_OPERATOR_GEOMETRY xHit = x + hitT*(x1 - x);
        const GPU_OPERATOR_GEOMETRY yHit = y + hitT*(y1 - y);
        const GPU_OPERATOR_GEOMETRY zHit = z + hitT*(z1 - z);
        remainingDt *= clampRange(GPU_OPERATOR_G(1.0) - hitT, GPU_OPERATOR_G(0.0), GPU_OPERATOR_G(1.0));
        if constexpr (!Preview)
        {
            if ((kind==0 || kind==ParticleFaceKinds::periodic) && next>=0 && next<s.nCells
                && s.reception.next && s.reception.next[i]==ugkp::PackingReception::denied
                && !tryPackingTransit(s,i,c,next))
            {
                const auto back=fmax(GPU_OPERATOR_G(0),facePlaneDistance(s,plane,xHit,yHit,zHit))
                    +GPU_OPERATOR_G(0.25)*cellClassificationTolerance(s,c);
                const auto bx=xHit-back*s.planeNx[plane];
                const auto by=yHit-back*s.planeNy[plane];
                const auto bz=zHit-back*s.planeNz[plane];
                if (pointInsideCell(s,c,bx,by,bz))
                {
                    x=bx; y=by; z=bz;
                }
                else
                {
                    if (!pointInsideCell(s,c,x,y,z))
                    {
                        x=s.Cx[c]; y=s.Cy[c]; z=s.Cz[c];
                        if (!pointInsideCell(s,c,x,y,z))
                        {
                            using namespace ugkp::diagnostics;
                            recordFatal(s.diagnostics,makeRecord(Code::TrajectoryStalled,39612,39,0,
                                EntityKind::Particle,i,c,remainingDt,dt));
                            return c;
                        }
                    }
                    const auto dx=xHit-x, dy=yHit-y, dz=zHit-z;
                    const auto x0=x, y0=y, z0=z;
                    GPU_OPERATOR_GEOMETRY lo=0,hi=1;
                    for (int j=0;j<40;++j)
                    {
                        const auto t=(lo+hi)*GPU_OPERATOR_G(0.5);
                        const auto a=x0+t*dx, b=y0+t*dy, d=z0+t*dz;
                        if (pointInsideCell(s,c,a,b,d))
                        {
                            lo=t; x=a; y=b; z=d;
                        }
                        else hi=t;
                    }
                }
                recordPackingBedHit(s,i,plane,remainingDt);
                // Each successful branch above checked this exact donor point.
                endpointInside = true;
                remainingDt=0;
                break;
            }
        }
#if GPU_OPERATOR_THERMAL
        if (spreadMarker == 0) spreadMarker = s.pStuckFaceId[i];
        if (spreadMarker < ugkp::spreadEligibleFace && kind != ParticleFaceKinds::contact)
            updateSpreadMarker(spreadMarkerAtCrossing(s,i,c,spreadMarker,xHit,yHit,zHit));
#endif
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
                return invalidParticleFlight<Preview>(s,i,c,plane);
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
            const auto resumeReflectedFlight = [&]()
            {
                vxStep -= normalImpulse*nx;
                vyStep -= normalImpulse*ny;
                vzStep -= normalImpulse*nz;
                if constexpr (!Preview)
                {
                    const auto reflect = [&](auto& ux, auto& uy, auto& uz)
                    {
                        const auto impulse = (1 + restitution)*(ux*nx + uy*ny + uz*nz);
                        ux -= impulse*nx;
                        uy -= impulse*ny;
                        uz -= impulse*nz;
                    };
                    reflect(s.pux[i], s.puy[i], s.puz[i]);
                    reflect(s.puxOld[i], s.puyOld[i], s.puzOld[i]);
                }
            };
            const auto wallUx = ugkwp::particleWallVelocityX(s,globalFaceId);
            const auto wallUy = ugkwp::particleWallVelocityY(s,globalFaceId);
            const auto wallUz = ugkwp::particleWallVelocityZ(s,globalFaceId);
            if (spreadMarker < ugkp::spreadEligibleFace && ugkp::sameSpreadWall(s,spreadMarker,globalFaceId))
            {
                const auto wallNormal = wallUx*nx + wallUy*ny + wallUz*nz;
                const auto clip = fmax(GPU_OPERATOR_G(0), un - fmin(wallNormal, GPU_OPERATOR_G(0)));
                vxStep -= clip*nx;
                vyStep -= clip*ny;
                vzStep -= clip*nz;
                if constexpr (!Preview)
                {
                    const auto slide = [&](auto& ux, auto& uy, auto& uz)
                    {
                        const auto inward = fmax(GPU_OPERATOR_G(0),
                            (ux-wallUx)*nx + (uy-wallUy)*ny + (uz-wallUz)*nz);
                        ux -= inward*nx;
                        uy -= inward*ny;
                        uz -= inward*nz;
                    };
                    const auto ux = s.pux[i], uy = s.puy[i], uz = s.puz[i];
                    slide(s.pux[i], s.puy[i], s.puz[i]);
                    slide(s.puxOld[i], s.puyOld[i], s.puzOld[i]);
                    ugkp::recordRejectedImpact(s,i,true,ux,uy,uz,wallUx,wallUy,wallUz);
                }
                updateSpreadMarker(ugkp::spreadBlockedFace(globalFaceId));
                continue;
            }
            if (spreadMarker < ugkp::spreadEligibleFace)
                updateSpreadMarker(ugkp::spreadEligibleFace);

            const GPU_OPERATOR_REAL occupied =
                s.particleWallOccupiedContactArea[globalFaceId]/s.magSf[globalFaceId];
            const GPU_OPERATOR_REAL acceptance =
                ugkp::wallImpactAcceptance(occupied, s.particleWallAcceptanceCoverage, solidImpact);
            bool rejected = !(acceptance > GPU_OPERATOR_R(0.0));
            if (!rejected && acceptance < GPU_OPERATOR_R(1.0))
            {
                if (!wallRngLoaded)
                {
                    wallRng = s.pRng[i];
                    wallRngLoaded = true;
                }
                rejected = !(uniform01Device(wallRng) < acceptance);
                if constexpr (!Preview) s.pRng[i] = wallRng;
            }
            if (rejected)
            {
                remainingDt = GPU_OPERATOR_G(0);
                if constexpr (!Preview)
                {
                    const auto ux = s.pux[i], uy = s.puy[i], uz = s.puz[i];
                    s.puxOld[i] = s.pux[i] = wallUx;
                    s.puyOld[i] = s.puy[i] = wallUy;
                    s.puzOld[i] = s.puz[i] = wallUz;
                    s.pStuckFaceId[i] = ugkp::spreadBlockedFace(globalFaceId);
                    ugkp::recordRejectedImpact(s,i,false,ux,uy,uz,wallUx,wallUy,wallUz);
                }
                break;
            }
            // Only the accepted solid branch can erode. A blocked liquid
            // that freezes near this wall is still subject to the lock above.
            if (solidImpact)
            {
                if constexpr (!Preview)
                    accountSolidImpact(s,i,globalFaceId,vxStep-wallUx,vyStep-wallUy,vzStep-wallUz,nx,ny,nz,0);
                resumeReflectedFlight();
                continue;
            }
            const unsigned char wallInteractionType =
                particleWallFaceInteraction(s,globalFaceId);
            const GPU_OPERATOR_GEOMETRY relativeNormal =
                (vxStep - wallUx)*nx
              + (vyStep - wallUy)*ny
              + (vzStep - wallUz)*nz;
            const GPU_OPERATOR_GEOMETRY normalSpeed = fabs(relativeNormal);

            const bool coldWall1D =
                wallInteractionType == Foam::gpuThermal::particleWallSolidifyingDeposition;
            const Foam::gpuThermal::FiniteWallContactImpact finiteImpact =
                Foam::gpuThermal::evaluateFiniteWallContactImpact
                (
                    particle,
                    s.pT[i],
                    s.pd[i],
                    normalSpeed,
                    s.particleWallContactAngleCosine,
                    coldWall1D
                );
            const auto contactDuration = GPU_CONTACT_DURATION(finiteImpact.contactDurationS);
            const double contactMaximumArea = double(finiteImpact.maximumAreaM2);
            const auto contactPeakFraction = GPU_CONTACT_PEAK(finiteImpact.peakTimeFraction);

            if (!finiteImpact.valid || !(contactDuration > 0))
            {
                if constexpr (!Preview) invalidColdContact(s,i,contactMaximumArea);
                return c;
            }
            if (contactMaximumArea == 0)
            {
                resumeReflectedFlight();
                continue;
            }
            remainingDt = GPU_OPERATOR_G(0.0);
            if constexpr (Preview) break;
            // The stored velocity reserves the isothermal normal and viscous tangential rebound.
            const GPU_OPERATOR_REAL reboundEnergy = coldWall1D
                ? Foam::gpuThermal::coldWallImpactReboundEnergy
                  (
                      finiteImpact.sphericalCap, finiteImpact.weber, finiteImpact.ohnesorge,
                      finiteImpact.betaMax, s.particleWallContactAngleCosine, s.particleWallCapEnergy
                  )
                : GPU_OPERATOR_R(0.0);
            s.pux[i] = 0;
            s.puy[i] = 0;
            s.puz[i] = 0;
            s.pStuck[i] = coldWall1D && !(reboundEnergy > GPU_OPERATOR_R(Foam::gpuThermal::coldWallNoReboundEnergy))
                ? Foam::gpuThermal::particleWallTransientDeposit   // no rebound energy: spreads and stays
                : Foam::gpuThermal::particleWallTransientRebound;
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
                if (!Foam::gpuWall::setColdReboundEnergy(s, i, reboundEnergy))
                {
                    invalidColdContact(s,i,reboundEnergy);
                    return c;
                }
                const GpuReal loss = Foam::gpuThermal::coldWallViscousTangentialLoss
                (
                    finiteImpact.peakTimeFraction, finiteImpact.betaMax, finiteImpact.ohnesorge,
                    GpuReal(finiteImpact.contactDurationS/finiteImpact.capillaryTimeS)
                );
                if (!(loss >= 0 && loss <= 1))
                {
                    invalidColdContact(s,i,loss);
                    return c;
                }
                const auto impulse = Foam::gpuThermal::coldWallImpulse<GPU_OPERATOR_GEOMETRY>
                (
                    vxStep-wallUx, vyStep-wallUy, vzStep-wallUz, nx,ny,nz,relativeNormal,
                    (GPU_OPERATOR_G(1)+GPU_OPERATOR_G(sqrt(reboundEnergy)))*relativeNormal,
                    GPU_OPERATOR_G(.5)*(GPU_OPERATOR_G(1)-reboundEnergy)*relativeNormal*relativeNormal, loss
                );
                s.puxOld[i] = vxStep - impulse.x;
                s.puyOld[i] = vyStep - impulse.y;
                s.puzOld[i] = vzStep - impulse.z;
                recordColdWallWork(s,i,-(wallUx*impulse.x+wallUy*impulse.y+wallUz*impulse.z));
                addColdWallProfileHeat(s,i,GpuReal(impulse.heat));
            }
            else
            {
                s.puxOld[i] = vxStep - normalImpulse*nx;
                s.puyOld[i] = vyStep - normalImpulse*ny;
                s.puzOld[i] = vzStep - normalImpulse*nz;
                clearColdWallParticleState(s, i);
            }
            break;
        }
#endif
        else if (kind==3 || kind==4)
        {
            return leaveParticleDomain<Preview>(s, i);
        }
        else
        {
            return invalidParticleFlight<Preview>(s,i,c,plane);
        }
    }

    // A direct endpoint was already classified at the same geometry precision.
    // Wall contacts, vetoes and zero-duration flights still check their final point.
    if (!endpointInside && !pointInsideCell(s,c,x,y,z))
    {
        const int plane=mostViolatedPlane(s,c,x,y,z);
        if (plane<0 || !locateFlightEntry(s,c,plane,facePlaneDistance(s,plane,x,y,z),x,y,z))
            return invalidParticleFlight<Preview>(s,i,c,plane);
    }
    if constexpr (!Preview)
    {
        s.px[i] = x;
        s.py[i] = y;
        s.pz[i] = z;
        if (!firstSegment) s.pCellId[i] = c;
    }
    return c;
}

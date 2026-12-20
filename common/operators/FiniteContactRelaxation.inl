



        const int faceI = s.pStuckFaceId[i];
        const GPU_OPERATOR_TIME duration = static_cast<GPU_OPERATOR_TIME>(s.pContactDuration[i]);
        const GPU_OPERATOR_REAL maximumArea = static_cast<GPU_OPERATOR_REAL>(s.pContactMaximumArea[i]);
        const GPU_OPERATOR_REAL peakTimeFraction =
            static_cast<GPU_OPERATOR_REAL>(s.pContactPeakFraction[i]);
        const GPU_OPERATOR_REAL damageArea = static_cast<GPU_OPERATOR_REAL>(s.pDepositionArea[i]);
        const GPU_OPERATOR_TIME age0 = clampRange(finiteOr(GPU_CONTACT_AGE(s, i), GPU_CONTACT_TIME_ZERO), GPU_CONTACT_TIME_ZERO, duration);
        if
        (
            faceI < 0 || faceI >= s.nFaces
        )
        {
            asm("trap;");
        }
        const GPU_OPERATOR_TIME activeDt = clampRange(dt, GPU_OPERATOR_R(0.0), duration - age0);
        const GPU_OPERATOR_TIME age1 = age0 + activeDt;
        if
        (
            activeDt > GPU_OPERATOR_R(0.0)
         && s.particleWallHeatTransferEnabled != 0
         && !coldWallContact
        )
        {
            const GPU_OPERATOR_REAL thetaMid = (age0 + GPU_OPERATOR_R(0.5)*activeDt)/duration;
            const GPU_OPERATOR_REAL contactAreaMid = fmax
            (
                maximumArea
               *Foam::gpuThermal::normalizedKinematicArea
                (
                    thetaMid, peakTimeFraction
                )
              - damageArea,
                GPU_OPERATOR_R(0.0)
            );
            const GPU_OPERATOR_REAL wallEffusivity =
                ugkwp::particleWallEffusivity(s,faceI,s.particleWallEffusivityByFace != nullptr
              ? s.particleWallEffusivityByFace[faceI]
              : sqrt
                (
                    s.particleWallDensityKgM3
                   *s.particleWallSpecificHeatJkgK
                   *s.particleWallConductivityWmK
                ));
            const GPU_OPERATOR_REAL physicalMass =
                ugkwp::ParticleMaterial{s.rhoSolid}.sphereMass(s.pd[i]);
            const GPU_OPERATOR_REAL conductanceTimeIntegral =
                Foam::gpuThermal::finiteContactWallConductanceTimeIntegral
                (
                    maximumArea,
                    contactAreaMid,
                    duration,
                    peakTimeFraction,
                    age0,
                    activeDt,
                    s.particleWallReflectionHeatTransferEfficiency
                   *s.particleWallContactAreaScale[faceI],
                    s.coldWallSolidificationParameters
                     .interfaceResistanceM2KW,
                    GPU_OPERATOR_R(0.0),
                    wallEffusivity,
                    s.coldWallSolidificationParameters
                     .wallTransientResistance != 0
                );
            const ParticleFiniteContactThermalCandidate result =
                particleFiniteContactThermalCandidateDevice
                (
                    s, i, ugkwp::particleWallTemperature(s,faceI), physicalMass, s.pm[i],
                    conductanceTimeIntegral
                );

            if(!result.valid){
                using namespace ugkp::diagnostics;
                recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,33000,33,0,
                    EntityKind::Particle,i,-1,conductanceTimeIntegral,0,0,Quantity::InternalEnergy));
                return;
            }
            commitParticleFiniteContactThermalCandidateDevice(s, i, result);
            atomicAddParticleWallEnergyByFace
            (
                s,
                s.particleWallReflectedEnergy,
                faceI,
                result.wallEnergyJ
            );
        }
        GPU_CONTACT_AGE(s, i) = age1;

        bool detach = false;
        bool enterLongDeposit = false;
        bool releaseAtRest = false;
        GPU_OPERATOR_REAL longDepositArea = GPU_OPERATOR_R(0.0);
        GPU_OPERATOR_REAL coldReboundEnergy = GPU_OPERATOR_R(0.0);
        GPU_OPERATOR_REAL coldSolidFraction = GPU_OPERATOR_R(0.0);
        const GPU_OPERATOR_REAL theta1 = age1/duration;
        const GPU_OPERATOR_REAL kinematicArea =
            maximumArea
           *Foam::gpuThermal::normalizedKinematicArea
            (
                theta1, peakTimeFraction, maximumArea, s.pd[i], coldWallContact
            );
        const GPU_OPERATOR_REAL frozenArea = coldWallContact
          ? static_cast<GPU_OPERATOR_REAL>(s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,i)])
          : GPU_OPERATOR_R(0.0);
        const GPU_OPERATOR_REAL effectiveContactArea =
            fmax(kinematicArea, frozenArea) - damageArea;
        if
        (
            wallStateAtStepStart
         == Foam::gpuThermal::particleWallTransientRebound
        )
        {
            detach = Foam::gpuThermal::reboundContactRelease
                (kinematicArea, frozenArea, damageArea);
            if (detach && coldWallContact)
            {
                // coldWall1D contact end: a deposit when pinned or without rebound energy, else a rebound.
                const GPU_OPERATOR_REAL mass = ugkwp::ParticleMaterial{s.rhoSolid}.sphereMass(s.pd[i]);
                coldSolidFraction = mass > GPU_OPERATOR_R(0.0)
                  ? static_cast<GPU_OPERATOR_REAL>
                    (
                        s.pColdRingSolidMass
                        [
                            Foam::gpuWall::coldWallSlot(s,i)*Foam::gpuThermal::coldWallRadialRingCount
                        ]
                    )/mass
                  : GPU_OPERATOR_R(0.0);
                coldReboundEnergy = Foam::gpuWall::coldReboundEnergy<GPU_OPERATOR_REAL>(s, i);
                if (Foam::gpuThermal::coldWallContactDeposits(frozenArea, coldReboundEnergy, coldSolidFraction))
                {
                    const Foam::gpuThermal::CapillaryDetachmentState capillary =
                        Foam::gpuThermal::evaluateCapillaryDetachmentState
                        (
                            ugkwp::ParticleMaterial{s.rhoSolid},
                            s.pT[i], s.pd[i], s.particleWallAdhesionEnergyScale,
                            s.particleWallContactAngleCosine
                        );
                    // Pinned: the frozen footprint; otherwise the drop settles to its equilibrium cap.
                    longDepositArea = (frozenArea > GPU_OPERATOR_R(0.0)
                        ? frozenArea : fmin(capillary.equilibriumContactAreaM2, maximumArea)) - damageArea;
                    enterLongDeposit = longDepositArea > GPU_OPERATOR_R(0.0);
                    detach = !enterLongDeposit;
                    releaseAtRest = detach;
                }
            }
        }
        else
        {
            const Foam::gpuThermal::CapillaryDetachmentState capillary =
                Foam::gpuThermal::evaluateCapillaryDetachmentState
                (
                    ugkwp::ParticleMaterial{s.rhoSolid},
                    s.pT[i], s.pd[i], s.particleWallAdhesionEnergyScale,
                    s.particleWallContactAngleCosine
                );
            const GPU_OPERATOR_REAL equilibriumArea =
                capillary.equilibriumContactAreaM2;
            const GPU_OPERATOR_REAL targetContactArea = fmin(equilibriumArea, maximumArea);
            longDepositArea =
                fmax(targetContactArea, frozenArea) - damageArea;
            detach = !(effectiveContactArea > GPU_OPERATOR_R(0.0));
            enterLongDeposit =
                !detach
             && theta1 >= peakTimeFraction
             &&
                (
                    kinematicArea <= targetContactArea
                 || !(kinematicArea > GPU_OPERATOR_R(0.0))
                );

        }

        if (detach)
        {
            GPU_OPERATOR_REAL lostKineticHeat = GPU_OPERATOR_R(0.0);
            if (coldWallContact && releaseAtRest)
            {
                // Footprint consumed by contact damage while it would deposit: leaves at rest.
                lostKineticHeat = GPU_OPERATOR_R(0.5)
                   *(s.puxOld[i]*s.puxOld[i] + s.puyOld[i]*s.puyOld[i] + s.puzOld[i]*s.puzOld[i]);
                s.puxOld[i] = GPU_OPERATOR_R(0.0);
                s.puyOld[i] = GPU_OPERATOR_R(0.0);
                s.puzOld[i] = GPU_OPERATOR_R(0.0);
            }
            else if (coldWallContact && coldReboundEnergy > GPU_OPERATOR_R(0.0))
            {
                // Rebound off the cold wall: the centre solid fraction phi (centre-ring solid mass over the
                // drop mass once the footprint is inside the centre ring) removes its share of the
                // isothermal rebound energy, V_n,out = sqrt(e_iso^2 - phi) V_n,in; the removed normal
                // kinetic energy heats the drop.
                const GPU_OPERATOR_REAL factor =
                    Foam::gpuThermal::coldWallSolidifiedReboundFactor(coldReboundEnergy, coldSolidFraction);
                const GPU_OPERATOR_REAL inverseArea = GPU_OPERATOR_R(1.0)/s.magSf[faceI];
                const GPU_OPERATOR_REAL nx = s.Sfx[faceI]*inverseArea;
                const GPU_OPERATOR_REAL ny = s.Sfy[faceI]*inverseArea;
                const GPU_OPERATOR_REAL nz = s.Sfz[faceI]*inverseArea;
                const GPU_OPERATOR_REAL savedNormal = s.puxOld[i]*nx + s.puyOld[i]*ny + s.puzOld[i]*nz;
                const GPU_OPERATOR_REAL normal = (GPU_OPERATOR_R(1.0) - factor)*savedNormal;
                lostKineticHeat = GPU_OPERATOR_R(0.5)*(GPU_OPERATOR_R(1.0) - factor*factor)*savedNormal*savedNormal;
                s.puxOld[i] -= normal*nx;
                s.puyOld[i] -= normal*ny;
                s.puzOld[i] -= normal*nz;
            }
            if (coldWallContact)
                ugkp::finishColdWallEnthalpy(s,i,lostKineticHeat);
            s.pux[i] = s.puxOld[i];
            s.puy[i] = s.puyOld[i];
            s.puz[i] = s.puzOld[i];
            s.pStuck[i] = Foam::gpuThermal::particleWallMobile;
            s.pStuckFaceId[i] = coldWallContact ? ugkp::spreadBlockedFace(faceI) : -1;
            s.pTheta[i] = GPU_OPERATOR_R(0.0);
            GPU_RESET_CONTACT_AGE(s, i)
            s.pDepositionArea[i] = 0.0;
            s.pContactDuration[i] = 0.0;
            s.pContactMaximumArea[i] = 0.0;
            s.pContactPeakFraction[i] = 0.0;
            clearColdWallParticleState(s, i);
        }
        else if (enterLongDeposit)
        {
            // The saved release velocity is dropped: its kinetic energy heats the deposited drop.
            if (coldWallContact)
                addColdWallProfileHeat(s, i, GpuReal(GPU_OPERATOR_R(0.5)
                   *(s.puxOld[i]*s.puxOld[i] + s.puyOld[i]*s.puyOld[i] + s.puzOld[i]*s.puzOld[i])));
            s.pStuck[i] = Foam::gpuThermal::particleWallDeposited;
            s.pTheta[i] = GPU_OPERATOR_R(0.0);
            GPU_RESET_CONTACT_AGE(s, i)
            s.pDepositionArea[i] = longDepositArea;
            s.puxOld[i] = GPU_OPERATOR_R(0.0);
            s.puyOld[i] = GPU_OPERATOR_R(0.0);
            s.puzOld[i] = GPU_OPERATOR_R(0.0);
        }

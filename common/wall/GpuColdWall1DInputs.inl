
        const int c = s.pCellId[i];
        if (c < 0 || c >= s.nCells)
        {
            asm("trap;");
        }
        const GpuReal dPart = clampMin
        (
            finiteOr(s.pd[i], s.particleDiameterFallback),
            GPU_R(1.0e-12)
        );
        const ugkwp::ParticleMaterial particle{s.rhoSolid};
        const GpuReal physicalMass = particle.sphereMass(dPart);
        const GpuReal physicalVolume = physicalMass/particle.density;
        const GpuReal parcelMultiplicity = s.pm[i]/physicalMass;

        GpuReal gasConductanceWK = GPU_R(0.0);
        const GpuReal gasTemperatureK = clampRange
        (
            finiteOr(s.couplingPrimitive[c].temperature, s.TgasMin),
            s.TgasMin,
            GPU_R(1.0e30)
        );
#ifndef GPU_PAIRED_PARTICLE_HEAT
        if
        (
            lane == 0
         && s.solveParticleTemperature != 0
         && s.particleGasHeatTransferModelId != 0
        )
        {
            const GpuReal rhoG = clampMin
            (
                finiteOr(s.couplingTransport[c].density, s.rhoMin),
                s.rhoMin
            );
            const GpuReal ugx = finiteOr(s.couplingPrimitive[c].ux, GPU_R(0.0));
            const GpuReal ugy = finiteOr(s.couplingPrimitive[c].uy, GPU_R(0.0));
            const GpuReal ugz = finiteOr(s.couplingPrimitive[c].uz, GPU_R(0.0));
            const GpuReal relMag = sqrt(ugx*ugx + ugy*ugy + ugz*ugz);
            const GpuReal re = rhoG*dPart*relMag/clampMin(ugkwp::gasCellMolecularViscosityAt(s,c,gasTemperatureK), GPU_R(1.0e-30));
            const GpuReal nu = GPU_R(2.0)
              + GPU_R(0.6)*sqrt(clampMin(re, GPU_R(0.0)))*ugkwp::gasCellPrandtlOneThird(s,c);
            gasConductanceWK = Foam::gpuThermal::finiteContactPi*dPart*nu
                *molecularGasConductivity(s,c,gasTemperatureK);
        }
        gasConductanceWK = __shfl_sync(mask, gasConductanceWK, 0, 8);
#endif
        const unsigned char wallState = s.pStuck[i];
        const bool finiteContact =
            wallState == Foam::gpuThermal::particleWallTransientRebound
         || wallState == Foam::gpuThermal::particleWallTransientDeposit;
        GpuReal maximumArea = static_cast<GpuReal>(s.pContactMaximumArea[i]);
        GpuReal intrinsicArea = GPU_R(0.0);
        GpuTime duration = static_cast<GpuTime>(s.pContactDuration[i]);
        GpuReal peakTimeFraction =
            static_cast<GpuReal>(s.pContactPeakFraction[i]);
        GpuTime activeDt = dt;
        if (finiteContact)
        {
            const GpuReal damageArea =
                static_cast<GpuReal>(s.pDepositionArea[i]);
            const GpuTime age0 = clampRange
            (
                finiteOr(s.pContactAge[i], GPU_R(0.0)),
                GPU_R(0.0),
                duration
            );
            activeDt = clampRange(dt, GPU_R(0.0), duration - age0);
            const GpuTime ageMid = age0 + GPU_R(0.5)*activeDt;
            const GpuReal kinematicAreaMid = maximumArea
              *Foam::gpuThermal::normalizedKinematicArea
                (
                    ageMid/duration, peakTimeFraction, maximumArea, s.pd[i], true
                );

            intrinsicArea = clampMin
            (
                fmax
                (
                    kinematicAreaMid,
                    static_cast<GpuReal>(s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,i)])
                ) - damageArea,
                GPU_R(0.0)
            );
        }
        else
        {
            intrinsicArea = static_cast<GpuReal>(s.pDepositionArea[i]);
        }

        if (!(activeDt > GPU_R(0.0)) || !(intrinsicArea > GPU_R(0.0)))
        {



            GpuReal gasOnlyMeanTemperature = GPU_R(0.0);
            const bool gasOnlyValid = advanceColdWall1DGasOnlyGroup
            (
                s, i, lane, mask, physicalMass, gasTemperatureK, gasConductanceWK,
                dt, activeDt, gasOnlyMeanTemperature
            );
            if (!gasOnlyValid)
            {
                asm("trap;");
            }
            if (lane == 0)
            {
                if constexpr(conservativelyAccounted)
                    s.pT[i]=particleEffectiveTemperatureDevice(s,i);
                else s.pT[i]=gasOnlyMeanTemperature;
            }
            return GpuReal(0);
        }
        GpuReal meanTemperature = GPU_R(0.0);
        GpuReal frozenArea = GPU_R(0.0);
        GpuReal wallEnergy = GPU_R(0.0);
        const GpuReal efficiency = finiteContact
          ? s.particleWallReflectionHeatTransferEfficiency
          : s.particleWallDepositionHeatTransferEfficiency;
        const GpuReal wallEffusivity =
            ugkwp::particleWallEffusivity(s,faceI,s.particleWallEffusivityByFace != nullptr
          ? s.particleWallEffusivityByFace[faceI]
          : sqrt
            (
                s.particleWallDensityKgM3
               *s.particleWallSpecificHeatJkgK
               *s.particleWallConductivityWmK
            ));

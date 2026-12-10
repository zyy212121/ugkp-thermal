



    const bool inputValid =
        true
     && s.pColdNodeSpecificEnthalpy != nullptr
     && s.pColdRingSolidMass != nullptr
     && s.pColdFrozenArea != nullptr
     && s.pColdContactAge != nullptr;
    if (!__all_sync(mask, inputValid))
    {
        return false;
    }

    const int nodeBase =
        Foam::gpuWall::coldWallSlot(s,particleI)*Foam::gpuThermal::coldWallAxialNodeCount;
    const int ringBase =
        Foam::gpuWall::coldWallSlot(s,particleI)*Foam::gpuThermal::coldWallRadialRingCount;
    const ColdWallThermalReal storedOldEnthalpy = static_cast<ColdWallThermalReal>
    (
        s.pColdNodeSpecificEnthalpy[nodeBase + lane]
    );
    using ThermalPair=ugkp::gpu::CompensatedValue<GpuReal>;
    const GpuReal entryRemainder=conservativelyAccounted?
        Foam::gpuWall::coldProfileRemainder<GpuReal>(s,particleI):GpuReal(0);
    const auto entryEnergy=ThermalPair{GpuReal(storedOldEnthalpy),0}.shifted(entryRemainder);
    auto nodeEnergy=entryEnergy;
    GpuReal publishedRemainder=entryRemainder;
    const ColdWallThermalReal oldEnthalpy=conservativelyAccounted?
        entryEnergy.high:storedOldEnthalpy;
    ColdWallThermalReal candidateEnthalpy = oldEnthalpy;
    ColdWallThermalReal guessedTemperature =
        coldWallCarryTemperature
        (
            oldEnthalpy,
            s.coldWallSolidificationParameters
        );
    ColdWallThermalReal ringSolidMass = static_cast<ColdWallThermalReal>
    (
        s.pColdRingSolidMass[ringBase + lane]
    );
    GpuTime profileContactAgeS = __shfl_sync
    (
        mask,
        lane == 0
          ? static_cast<GpuTime>(s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)])
          : GPU_R(0.0),
        0,
        8
    );
    ColdWallThermalReal frozenArea = __shfl_sync
    (
        mask,
        lane == 0
          ? static_cast<ColdWallThermalReal>(s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,particleI)])
          : GPU_R(0.0),
        0,
        8
    );
    [[maybe_unused]] const ColdWallThermalReal meanOldEnthalpy = coldWall1DGroupSum(oldEnthalpy/GPU_R(8.0), mask);
    ColdWallThermalReal gasSpecificEnthalpyIncrement = GPU_R(0.0);
    [[maybe_unused]] const GpuTime gasDeltaTSeconds = gasExchangeDurationS == -1.0
      ? deltaTSeconds : gasExchangeDurationS;
#ifndef GPU_PAIRED_PARTICLE_HEAT
    if (lane == 0)
    {
        Foam::gpuThermal::coldWallGasSpecificEnthalpyIncrement
        (
            meanOldEnthalpy, physicalMassKg, gasTemperatureK, gasConductanceWK,
            gasDeltaTSeconds, s.coldWallSolidificationParameters,
            gasSpecificEnthalpyIncrement
        );
    }

    gasSpecificEnthalpyIncrement = __shfl_sync(mask, gasSpecificEnthalpyIncrement, 0, 8);
#endif

#ifdef GPU_PAIRED_PARTICLE_HEAT
    if (deltaTSeconds == 0.0) {
        meanTemperatureK = static_cast<GpuReal>(coldWallCarryTemperature(meanOldEnthalpy,s.coldWallSolidificationParameters));
        frozenFootprintAreaM2 = frozenArea; wallEnergyJ = GPU_R(0.0);
        return true;
    }
#endif
    const ColdWallThermalReal contactArea = Foam::gpuThermal::coldWallClamp
    (
        intrinsicContactAreaM2,
        GPU_REAL_MIN,
        maximumAreaM2
    );
    const ColdWallThermalReal filmThickness = physicalVolumeM3/contactArea;
    const ColdWallThermalReal nodeThickness = filmThickness/GPU_R(8.0);
    const ColdWallThermalReal nodeMass = physicalMassKg/GPU_R(8.0);
    const ColdWallThermalReal nodeGasPower = nodeMass*gasSpecificEnthalpyIncrement
      /(GpuReal(deltaTSeconds) + GPU_REAL_MIN);
    const ColdWallThermalReal ringArea = maximumAreaM2/GPU_R(8.0);
    const ColdWallThermalReal ringInnerArea = static_cast<ColdWallThermalReal>(lane)*ringArea;
    const ColdWallThermalReal ringWetArea = Foam::gpuThermal::coldWallClamp
    (
        contactArea - ringInnerArea,
        GPU_R(0.0),
        ringArea
    );
    const ColdWallThermalReal radialFraction = (static_cast<ColdWallThermalReal>(lane) + GPU_R(0.5))/GPU_R(8.0);
    const ColdWallThermalReal spreadCoordinate = GPU_R(1.0) - std::sqrt
    (
        Foam::gpuThermal::coldWallClamp(GPU_R(1.0) - radialFraction, GPU_R(0.0), GPU_R(1.0))
    );
    const GpuTime firstWetAge =
        contactDurationS*peakTimeFraction*spreadCoordinate;
    const GpuTime profileContactAge1S = profileContactAgeS + deltaTSeconds;
    const GpuTime localAge0 = profileContactAgeS > firstWetAge
      ? profileContactAgeS - firstWetAge
      : GPU_R(0.0);
    const GpuTime localAge1 = profileContactAge1S > firstWetAge
      ? profileContactAge1S - firstWetAge
      : GPU_R(0.0);
    ColdWallThermalReal ringCoolingPower = GPU_R(0.0);
    ColdWallThermalReal acceptedWallPower = GPU_R(0.0);
    ColdWallThermalReal previousBottomConductivity = GPU_R(-1.0);
    ColdWallThermalReal ringConductance = GPU_R(0.0);
    ColdWallThermalReal wallConductance = GPU_R(0.0);




    const ColdWallThermalReal postGasTemperature = coldWallCarryTemperature
        (oldEnthalpy + gasSpecificEnthalpyIncrement, s.coldWallSolidificationParameters);
    const ColdWallThermalReal solidusTemperature =
        Foam::gpuThermal::coldWallSolidusTemperature(s.coldWallSolidificationParameters);
    const bool initiallyAllSolid = __all_sync(mask, postGasTemperature <= solidusTemperature);
    if (initiallyAllSolid)
    {
        if constexpr(conservativelyAccounted){
            nodeEnergy=entryEnergy.shifted(gasSpecificEnthalpyIncrement);
            candidateEnthalpy=nodeEnergy.high;
        }else candidateEnthalpy = oldEnthalpy + gasSpecificEnthalpyIncrement;
        guessedTemperature = postGasTemperature;
    }

    bool reusePublish=false;
    if constexpr(publish && conservativelyAccounted)reusePublish=publishCache!=nullptr;
    if(reusePublish){
        candidateEnthalpy=publishCache[lane];
        nodeEnergy=ThermalPair{candidateEnthalpy,publishCache[8+lane]};
        guessedTemperature=publishCache[16+lane];
        ringConductance=publishCache[24+lane];
    }
    else for
    (
        int iteration = 0;
        iteration == 0 || iteration < s.coldWallSolidificationParameters.nonlinearIterations;
        ++iteration
    )
    {

        const ColdWallThermalReal solidFraction = coldWall1DSolidFractionFromKnownTemperature
        (
            guessedTemperature,
            s.coldWallSolidificationParameters
        );
        const ColdWallThermalReal conductivity =
            solidFraction*s.coldWallSolidificationParameters.solidThermalConductivityWmK
          + (GPU_R(1.0) - solidFraction)*Foam::gpuThermal::aluminaThermalConductivityWmK;
        const ColdWallThermalReal bottomConductivity =
            __shfl_sync(mask, conductivity, 0, 8);



        if (iteration == 0 || bottomConductivity != previousBottomConductivity)
        {
            const ColdWallThermalReal particleResistance =
                GPU_R(0.5)*nodeThickness/bottomConductivity;
            const ColdWallThermalReal ringConductanceIntegral =
                Foam::gpuThermal::wallInterfaceConductanceTimeIntegral
                (
                    ringWetArea,
                    thermalAreaFactor,
                    localAge0,
                    localAge1,
                    s.coldWallSolidificationParameters.interfaceResistanceM2KW,
                    particleResistance,
                    wallEffusivity,
                    s.coldWallSolidificationParameters.wallTransientResistance != 0
                );
            ringConductance = ringConductanceIntegral/(GpuReal(deltaTSeconds) + GPU_REAL_MIN);
            wallConductance = coldWall1DGroupSum(ringConductance, mask);
            previousBottomConductivity = bottomConductivity;
        }
        const ColdWallThermalReal bottomTemperature =
            __shfl_sync(mask, guessedTemperature, 0, 8);
        ringCoolingPower =
            ringConductance*((bottomTemperature - wallTemperatureK) - wallTemperatureLow);

        const ColdWallThermalReal rightConductivity =
            __shfl_down_sync(mask, conductivity, 1, 8);
        const ColdWallThermalReal faceConductance = lane + 1 < 8
          ? GPU_R(2.0)*conductivity*rightConductivity
           /(conductivity + rightConductivity + GPU_REAL_MIN)
           *contactArea/nodeThickness
          : GPU_R(0.0);
        const ColdWallThermalReal leftFaceConductance =
            __shfl_up_sync(mask, faceConductance, 1, 8);
        const ColdWallThermalReal capacity = nodeMass
          *coldWallCarrySpecificHeat
            (
                guessedTemperature,
                s.coldWallSolidificationParameters
            )/(GpuReal(deltaTSeconds) + GPU_REAL_MIN);
        ColdWallThermalReal lower = lane > 0 ? -leftFaceConductance : GPU_R(0.0);
        ColdWallThermalReal diagonal = capacity
          + (lane > 0 ? leftFaceConductance : GPU_R(0.0))
          + (lane + 1 < 8 ? faceConductance : GPU_R(0.0));
        ColdWallThermalReal upper = lane + 1 < 8 ? -faceConductance : GPU_R(0.0);

        // In a coupled trial solve for T - wall.high. Both sides then use the
        // same two-part face temperature, even when its low part is sub-ULP.
        const ColdWallThermalReal coordinate=conservativelyAccounted
            ? guessedTemperature-wallTemperatureK : guessedTemperature;
        ColdWallThermalReal rightHandSide = capacity*coordinate
          + nodeMass*(conservativelyAccounted?entryEnergy.minus(nodeEnergy).high:(oldEnthalpy - candidateEnthalpy))
           /(GpuReal(deltaTSeconds) + GPU_REAL_MIN)
          + nodeGasPower;
        if (lane == 0)
        {
            diagonal += wallConductance;
            rightHandSide += wallConductance*(conservativelyAccounted
                ? wallTemperatureLow : wallTemperatureK);
        }
        const ColdWallThermalReal solvedTemperature = coldWall1DPcrSolve
        (
            lower,
            diagonal,
            upper,
            rightHandSide,
            lane,
            mask
        );
        const ColdWallThermalReal rightSolvedTemperature =
            __shfl_down_sync(mask, solvedTemperature, 1, 8);
        const ColdWallThermalReal internalPower = lane + 1 < 8
          ? faceConductance*(solvedTemperature - rightSolvedTemperature)
          : GPU_R(0.0);
        const ColdWallThermalReal leftInternalPower =
            __shfl_up_sync(mask, internalPower, 1, 8);
        const ColdWallThermalReal wallPower = wallConductance
          *(__shfl_sync(mask, solvedTemperature, 0, 8)
                - (conservativelyAccounted ? wallTemperatureLow : wallTemperatureK));
        ColdWallThermalReal power =
            (lane > 0 ? leftInternalPower : GPU_R(0.0))
          - (lane + 1 < 8 ? internalPower : GPU_R(0.0));
        if (lane == 0)
        {
            power -= wallPower;
        }
        if constexpr(conservativelyAccounted){
            // Equal and opposite internal face powers cancel before rounding the
            // mean energy. Each node keeps its own high part after this solve.
            const auto internal=lane+1<8 ? ThermalPair{solvedTemperature,0}.shifted(-rightSolvedTemperature).times(faceConductance):ThermalPair{};
            ThermalPair left{__shfl_up_sync(mask,internal.high,1,8),__shfl_up_sync(mask,internal.low,1,8)};
            if(lane==0)left={};
            auto net=left.minus(internal);
            const auto boundaryPower=ThermalPair{__shfl_sync(mask,solvedTemperature,0,8),0}.shifted(-wallTemperatureLow).times(wallConductance);
            if(lane==0)net=net.minus(boundaryPower);
            nodeEnergy=entryEnergy.shifted(gasSpecificEnthalpyIncrement);
            nodeEnergy.add(net.times(GpuReal(deltaTSeconds)).dividedBy({nodeMass,0}));
            candidateEnthalpy=nodeEnergy.high;
        }else {
            candidateEnthalpy = oldEnthalpy
          + gasSpecificEnthalpyIncrement
          + GpuReal(deltaTSeconds)*power/nodeMass;
        }
        guessedTemperature =
            coldWallCarryTemperature
            (
                candidateEnthalpy,
                s.coldWallSolidificationParameters
            );
        acceptedWallPower = wallPower;


        if (iteration == 0 && initiallyAllSolid && __all_sync(mask, guessedTemperature <= solidusTemperature))
            break;
    }
    if constexpr(!publish && conservativelyAccounted){
        if(publishCache){
            publishCache[lane]=candidateEnthalpy;
            publishCache[8+lane]=nodeEnergy.low;
            publishCache[16+lane]=guessedTemperature;
            publishCache[24+lane]=ringConductance;
        }
    }

    if constexpr (conservativelyAccounted){
        // Account for exactly the node enthalpies that will be published, including
        // gas heat where it is solved here. Both sides receive the same extensive J.
        publishedRemainder=__shfl_sync(mask,coldWall1DGroupSum(nodeEnergy.low/GpuReal(8),mask),0,8);
        const GpuReal after=static_cast<GpuReal>(candidateEnthalpy);
        auto change=ugkp::gpu::CompensatedValue<GpuReal>{static_cast<GpuReal>(storedOldEnthalpy),0};
        change.add(-after);
        change.add(static_cast<GpuReal>(gasSpecificEnthalpyIncrement));
        auto mean=change.times(GpuReal(.125));
        for(int stride=4;stride;stride/=2){
            const ugkp::gpu::CompensatedValue<GpuReal> other{
                __shfl_down_sync(mask,mean.high,stride,8),__shfl_down_sync(mask,mean.low,stride,8)};
            if(lane<stride)mean.add(other);
        }
        mean.add(entryRemainder);
        mean.add(-publishedRemainder);
        wallEnergyJ=mean.times(representedMassKg).high;
    }
    if constexpr (!publish) return true;
    if constexpr(conservativelyAccounted)
        if(!lane)Foam::gpuWall::setColdProfileRemainder(s,particleI,publishedRemainder);
#include "GpuColdWall1DPublish.inl"

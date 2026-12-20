
    ringCoolingPower = ringConductance*
        ((__shfl_sync(mask, guessedTemperature, 0, 8) - wallTemperatureK) - wallTemperatureLow);
    ColdWallThermalReal connectedFraction = coldWall1DSolidFractionFromKnownTemperature
    (
        guessedTemperature,
        s.coldWallSolidificationParameters
    );
    connectedFraction = coldWall1DGroupMinPrefix
    (
        connectedFraction,
        lane,
        mask
    );
    const ColdWallThermalReal connectedMass = coldWall1DGroupSum
    (
        nodeMass*connectedFraction,
        mask
    );
    const ColdWallThermalReal ringCapacity =
        Foam::gpuThermal::coldWallRingCapacity(physicalMassKg,ringWetArea,contactArea);
    ringSolidMass = Foam::gpuThermal::coldWallClamp(ringSolidMass,GPU_R(0.0),ringCapacity);
    ColdWallThermalReal assignedMass = coldWall1DGroupSum(ringSolidMass, mask);
    if (connectedMass < assignedMass && assignedMass > GPU_R(0.0))
    {
        ringSolidMass *= connectedMass/assignedMass;
        assignedMass = connectedMass;
    }
    ColdWallThermalReal remainingMass = connectedMass - assignedMass;
    for
    (
        int pass = 0;
        pass < 8 && remainingMass > GPU_R(1.0e-18)*physicalMassKg;
        ++pass
    )
    {
        const ColdWallThermalReal available = ringCapacity - ringSolidMass;
        const ColdWallThermalReal cooling = ringCoolingPower > GPU_R(0.0)
          ? ringCoolingPower
          : GPU_R(0.0);
        const ColdWallThermalReal weight = available > GPU_R(0.0)
          ? (cooling > GPU_R(0.0) ? cooling : ringWetArea)
          : GPU_R(0.0);
        const ColdWallThermalReal weightSum = coldWall1DGroupSum(weight, mask);
        if (!(weightSum > GPU_R(0.0)))
        {
            break;
        }
        const ColdWallThermalReal requested = remainingMass*weight/weightSum;
        const ColdWallThermalReal addition = available > GPU_R(0.0)
          ? (requested < available ? requested : available)
          : GPU_R(0.0);
        ringSolidMass += addition;
        const ColdWallThermalReal allocated = coldWall1DGroupSum(addition, mask);
        remainingMass -= allocated;
        if (!(allocated > GPU_R(0.0)))
        {
            break;
        }
    }

    const ColdWallThermalReal localSolidFraction = ringCapacity > GPU_R(0.0)
      ? ringSolidMass/ringCapacity : GPU_R(0.0);
    // Pinning threshold: the contact's isothermal rebound energy fraction e_iso^2
    // (solidified volume takes the rebound energy); contacts without it do not pin.
    const ColdWallThermalReal storedReboundEnergy =
        Foam::gpuWall::coldReboundEnergy<ColdWallThermalReal>(s, particleI);
    const unsigned int eligibleMask = __ballot_sync
    (
        mask,
        ringWetArea > GPU_R(0.0)
     && storedReboundEnergy > GPU_R(0.0)
     && localSolidFraction >= storedReboundEnergy
    ) >> (__ffs(mask) - 1);
    const unsigned int lowerMask = (1u << (lane + 1)) - 1u;
    const bool connectedRing =
        (eligibleMask & lowerMask) == lowerMask;
    const ColdWallThermalReal candidateFrozenArea = coldWall1DGroupSum
    (
        connectedRing ? ringWetArea : GPU_R(0.0),
        mask
    );
    if (candidateFrozenArea > frozenArea)
    {
        frozenArea = candidateFrozenArea;
    }
    profileContactAgeS += deltaTSeconds;


    s.pColdNodeSpecificEnthalpy[nodeBase + lane] = candidateEnthalpy;
    s.pColdRingSolidMass[ringBase + lane] =
        ringSolidMass;
    if (lane == 0)
    {
        s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)] =
            static_cast<GpuTime>(profileContactAgeS);
        s.pColdFrozenArea[Foam::gpuWall::coldWallSlot(s,particleI)] = frozenArea;
    }
    const ColdWallThermalReal meanEnthalpy = coldWall1DGroupSum
      (static_cast<ColdWallThermalReal>(s.pColdNodeSpecificEnthalpy[nodeBase+lane])/GPU_R(8.0),mask);
    ColdWallThermalReal groupMeanTemperature = GPU_R(0.0);
    if (lane == 0)
    {
        groupMeanTemperature =
            coldWallCarryTemperature
            (
                meanEnthalpy+(conservativelyAccounted?publishedRemainder:GpuReal(0)),
                s.coldWallSolidificationParameters
            );
    }
    meanTemperatureK = __shfl_sync(mask, groupMeanTemperature, 0, 8);
    frozenFootprintAreaM2 = frozenArea;
    if constexpr (!conservativelyAccounted) wallEnergyJ = acceptedWallPower*GpuReal(deltaTSeconds);
    return true;

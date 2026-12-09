#pragma once
#include <type_traits>



__device__ inline bool advanceColdWall1DGasOnlyGroup
(
    DeviceState& s,
    const int particleI,
    const int lane,
    const unsigned int mask,
    const GpuReal physicalMassKg,
    const GpuReal gasTemperatureK,
    const GpuReal gasConductanceWK,
    const GpuTime deltaTSeconds,
    const GpuTime activeContactDeltaTSeconds,
    GpuReal& meanTemperatureK
)
{
    using namespace Foam::gpuThermal;
    const bool inputValid = true
     && s.pColdNodeSpecificEnthalpy != nullptr
     && s.pColdRingSolidMass != nullptr
     && s.pColdFrozenArea != nullptr
     && s.pColdContactAge != nullptr;
    if (!__all_sync(mask, inputValid))
    {
        return false;
    }
    const int nodeBase = Foam::gpuWall::coldWallSlot(s,particleI)*coldWallAxialNodeCount;
    const int ringBase = Foam::gpuWall::coldWallSlot(s,particleI)*coldWallRadialRingCount;
#ifdef GPU_PAIRED_PARTICLE_HEAT


    const GpuReal effectiveH = GpuReal(s.pColdNodeSpecificEnthalpy[nodeBase+lane]);
    const GpuReal temperature = coldWallCarryTemperature(effectiveH,s.coldWallSolidificationParameters);
    const GpuReal meanH = coldWall1DGroupSum(GpuReal(s.pColdNodeSpecificEnthalpy[nodeBase+lane])/8.0f,mask);
    const GpuReal fraction = coldWall1DGroupMinPrefix(coldWallCarryFraction(temperature,s.coldWallSolidificationParameters),lane,mask);
    const GpuReal connectedMass = coldWall1DGroupSum(GpuReal(physicalMassKg)*fraction/8.0f,mask);
    const GpuReal assignedMass = coldWall1DGroupSum(GpuReal(s.pColdRingSolidMass[ringBase+lane]),mask);
    const GpuTime oldAge = s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)];
    const GpuTime nextAge = oldAge+activeContactDeltaTSeconds;

    __syncwarp(mask);
    if(connectedMass<assignedMass && assignedMass>0.0f)
      s.pColdRingSolidMass[ringBase+lane]=GpuReal(s.pColdRingSolidMass[ringBase+lane])*connectedMass/assignedMass;
    if(lane==0)s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)]=nextAge;
    meanTemperatureK=static_cast<GpuReal>(coldWallCarryTemperature(meanH,s.coldWallSolidificationParameters));
    (void)gasTemperatureK;(void)gasConductanceWK;
    return true;
#else
    const GpuReal oldEnthalpy = static_cast<GpuReal>
    (
        s.pColdNodeSpecificEnthalpy[nodeBase + lane]
    );
    GpuReal ringSolidMass = static_cast<GpuReal>(s.pColdRingSolidMass[ringBase + lane]);
    const GpuTime oldAge = __shfl_sync
    (
        mask, lane == 0 ? static_cast<GpuTime>(s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)]) : 0.0f, 0, 8
    );
    const GpuTime newAge = oldAge + activeContactDeltaTSeconds;
    const GpuReal meanOldEnthalpy = coldWall1DGroupSum(oldEnthalpy/GPU_R(8.0f), mask);
    GpuReal gasIncrement = GPU_R(0.0f);
    if (lane == 0)
    {
        coldWallGasSpecificEnthalpyIncrement
        (
            meanOldEnthalpy, physicalMassKg, gasTemperatureK, gasConductanceWK,
            deltaTSeconds, s.coldWallSolidificationParameters, gasIncrement
        );
    }

    gasIncrement = __shfl_sync(mask, gasIncrement, 0, 8);
    const GpuReal candidateEnthalpy = oldEnthalpy + gasIncrement;
    const auto storedEnthalpy = static_cast<typename std::remove_reference<decltype(s.pColdNodeSpecificEnthalpy[0])>::type>(candidateEnthalpy);



    if (gasIncrement > GPU_R(0.0f))
    {
        GpuReal connectedFraction = coldWallSolidFraction
        (
            static_cast<GpuReal>(storedEnthalpy), s.coldWallSolidificationParameters
        );
        connectedFraction = coldWall1DGroupMinPrefix(connectedFraction, lane, mask);
        const GpuReal connectedMass = coldWall1DGroupSum
        (
            physicalMassKg/GPU_R(8.0f)*connectedFraction, mask
        );
        const GpuReal assignedMass = coldWall1DGroupSum(ringSolidMass, mask);

        if (connectedMass < assignedMass && assignedMass > GPU_R(0.0f))
        {
            ringSolidMass *= connectedMass/assignedMass;
        }
    }

    const GpuReal meanEnthalpy = coldWall1DGroupSum
    (
        static_cast<GpuReal>(storedEnthalpy)/GPU_R(8.0f), mask
    );
    GpuReal meanTemperature = GPU_R(0.0f);
    if (lane == 0)
    {
        meanTemperature = coldWallTemperatureFromSpecificEnthalpyK
        (
            meanEnthalpy, s.coldWallSolidificationParameters
        );
    }
    meanTemperature = __shfl_sync(mask, meanTemperature, 0, 8);


    s.pColdNodeSpecificEnthalpy[nodeBase + lane] = storedEnthalpy;
    s.pColdRingSolidMass[ringBase + lane] = ringSolidMass;
    if (lane == 0)
    {
        s.pColdContactAge[Foam::gpuWall::coldWallSlot(s,particleI)] = newAge;
    }
    meanTemperatureK = meanTemperature;
    return true;
#endif
}

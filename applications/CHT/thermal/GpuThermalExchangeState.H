#ifndef GpuThermalExchangeState_H
#define GpuThermalExchangeState_H

#include "dictionary.H"
#include "fileName.H"
#include "label.H"
#include "labelList.H"
#include "scalar.H"
#include "scalarField.H"
#include "word.H"
#include "volFieldsFwd.H"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace Foam
{

class Time;
class fvMesh;

namespace gpuThermal
{

class ThermalExchangeStateError
:
    public std::runtime_error
{
public:
    explicit ThermalExchangeStateError(const std::string& message);
};

struct ThermalExchangeRestartState
{
    bool initialState{true};
    std::uint64_t exchangeSequence{0};
    label completedTimeIndex{0};
    scalar completedSimulationTimeS{0};
    scalar completedRadiationSimulationTimeS{0};
    scalar previousExchangeSimulationTimeS{0};
    bool gasWallLedgerConsumed{false};
    bool particleWallLedgerConsumed{false};
    bool particleRadiationApplied{false};
    bool solidStateUpdated{false};
    bool wallTemperatureUploaded{false};
    bool particleMomentsRebuilt{false};
};

struct ThermalExchangeWriteDecision
{
    bool exchangeRequired{false};
    std::uint64_t exchangeSequence{0};
    label timeIndex{0};
    scalar simulationTimeS{0};
    scalar deltaTExchangeS{0};
};

struct PendingWallEnergyLedgerSnapshot
{
    scalar checkpointSimulationTimeS{0};
    scalar completedExchangeSimulationTimeS{0};
    label nMeshFaces{0};
    labelList faceIds;
    scalarField gasConvectiveEnergyJ;
    scalarField particleDepositedEnergyJ;
    scalarField particleReflectedEnergyJ;
    scalarField reboundOutputJ;
    scalarField lensOutputJ;
};

class ThermalExchangeWriteEventStateMachine
{
    ThermalExchangeRestartState committedState_;
    bool pendingExchange_;
    ThermalExchangeWriteDecision pendingDecision_;

public:
    explicit ThermalExchangeWriteEventStateMachine
    (
        const ThermalExchangeRestartState& committedState
    );

    const ThermalExchangeRestartState& committedState() const;

    bool hasPendingExchange() const;

    ThermalExchangeWriteDecision prepareWriteEvent
    (
        bool writeTime,
        label timeIndex,
        scalar simulationTimeS
    );

    void cancelPreparedExchange();

    void commitPreparedExchange
    (
        const ThermalExchangeRestartState& completedState
    );
};

class ThermalRestartPreflight
{
public:
    static const word& stateObjectName();

    static const fileName& pendingWallEnergyObjectName();

    static ThermalExchangeRestartState validateBeforeResidentInitialise
    (
        const Time& runTime,
        const fvMesh& fluidMesh
    );

    static PendingWallEnergyLedgerSnapshot readPendingWallEnergyLedgers
    (
        const fileName& timeDirectory,
        scalar checkpointSimulationTimeS,
        scalar completedExchangeSimulationTimeS,
        label nMeshFaces
    );

    static dictionary stateDictionary
    (
        const ThermalExchangeRestartState& state
    );

    static ThermalExchangeRestartState stateFromDictionary
    (
        const dictionary& stateDictionary,
        const fileName& sourceName = fileName("thermalExchangeState")
    );

};

}                        
}                  

#endif

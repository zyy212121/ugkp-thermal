#include "GpuThermalExchangeState.H"

#include "IFstream.H"
#include "IOobject.H"
#include "ITstream.H"
#include "List.H"
#include "OSspecific.H"
#include "Pstream.H"
#include "PtrList.H"
#include "Switch.H"
#include "Time.H"
#include "entry.H"
#include "fvMesh.H"
#include "polyBoundaryMesh.H"
#include "polyPatch.H"
#include "token.H"
#include "volFields.H"
#include "autoPtr.H"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{

using Foam::dictionary;
using Foam::entry;
using Foam::fileName;
using Foam::fvMesh;
using Foam::gpuThermal::ThermalExchangeRestartState;
using Foam::gpuThermal::ThermalExchangeStateError;
using Foam::gpuThermal::PendingWallEnergyLedgerSnapshot;
using Foam::gpuThermal::ThermalRestartPreflight;
using Foam::label;
using Foam::scalar;
using Foam::word;

[[noreturn]] void stateError(const std::string& message)
{
    throw ThermalExchangeStateError(message);
}

std::string pathText(const fileName& path)
{
    return std::string(path.c_str());
}

void requireEntry
(
    const dictionary& dict,
    const word& key,
    const fileName& source
)
{
    if (!dict.found(key, false, false))
    {
        stateError
        (
            "missing required entry '" + std::string(key.c_str())
          + "' in " + pathText(source)
        );
    }
}

std::string readTextToken
(
    const dictionary& dict,
    const word& key,
    const fileName& source
)
{
    requireEntry(dict, key, source);
    Foam::ITstream& stream = dict.lookup(key, false, false);
    Foam::token value(stream);
    std::string result;
    if (value.isString())
    {
        result = value.stringToken().c_str();
    }
    else if (value.isWord())
    {
        result = value.wordToken().c_str();
    }
    else if (value.isLabel())
    {
        result = std::to_string(value.labelToken());
    }
    else
    {
        stateError
        (
            "entry '" + std::string(key.c_str())
          + "' must contain exactly one text/integer token in "
          + pathText(source)
        );
    }

    if (stream.nRemainingTokens() != 0)
    {
        stateError
        (
            "entry '" + std::string(key.c_str())
          + "' has trailing tokens in " + pathText(source)
        );
    }
    return result;
}

std::uint64_t parseSequence
(
    const dictionary& dict,
    const fileName& source
)
{
    const std::string text = readTextToken(dict, "exchangeSequence", source);
    if (text.empty())
    {
        stateError("invalid exchangeSequence in " + pathText(source));
    }

    std::size_t consumed = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &consumed, 10);
    }
    catch (const std::exception&)
    {
        stateError("invalid exchangeSequence in " + pathText(source));
    }
    if (consumed != text.size())
    {
        stateError("invalid exchangeSequence in " + pathText(source));
    }
    return static_cast<std::uint64_t>(value);
}

dictionary readDictionaryFile(const fileName& path)
{
    if (!Foam::isFile(path))
    {
        stateError("missing restart file " + pathText(path));
    }

    Foam::IFstream stream(path);
    if (!stream.good())
    {
        stateError("cannot open restart dictionary " + pathText(path));
    }
    return dictionary(stream);
}

struct PendingWallEnergyEntry
{
    label face{-1};
    scalar gasEnergyJ{0};
    scalar depositedEnergyJ{0};
    scalar reflectedEnergyJ{0};
};

Foam::Istream& operator>>
(
    Foam::Istream& stream,
    PendingWallEnergyEntry& value
)
{
    stream.readBegin("pending wall-energy ledger entry");
    stream >> value.face >> value.gasEnergyJ >> value.depositedEnergyJ
           >> value.reflectedEnergyJ;
    stream.readEnd("pending wall-energy ledger entry");
    return stream;
}

PendingWallEnergyLedgerSnapshot readPendingWallEnergyLedgersImpl
(
    const fileName& timeDirectory,
    const scalar checkpointSimulationTimeS,
    const scalar completedExchangeSimulationTimeS,
    const label nMeshFaces
)
{
    const fileName path
    (
        timeDirectory/ThermalRestartPreflight::pendingWallEnergyObjectName()
    );
    const dictionary dict = readDictionaryFile(path);
    requireEntry(dict, "entries", path);
    PendingWallEnergyLedgerSnapshot result;
    result.checkpointSimulationTimeS = dict.lookupOrDefault<scalar>
        ("checkpointSimulationTimeS", checkpointSimulationTimeS);
    result.completedExchangeSimulationTimeS = dict.lookupOrDefault<scalar>
        ("completedExchangeSimulationTimeS", completedExchangeSimulationTimeS);
    result.nMeshFaces = nMeshFaces;
    const Foam::List<PendingWallEnergyEntry> entries
    (
        dict.lookup("entries", false, false)
    );
    const label nEntries = entries.size();
    result.faceIds.setSize(nEntries);
    result.gasConvectiveEnergyJ.setSize(nEntries);
    result.particleDepositedEnergyJ.setSize(nEntries);
    result.particleReflectedEnergyJ.setSize(nEntries);
    forAll(entries, entryI)
    {
        const PendingWallEnergyEntry& value = entries[entryI];
        if
        (
            value.face < 0
         || value.face >= nMeshFaces
        )
        {
            stateError("invalid pending wall-energy ledger entry in " + pathText(path));
        }
        result.faceIds[entryI] = value.face;
        result.gasConvectiveEnergyJ[entryI] = value.gasEnergyJ;
        result.particleDepositedEnergyJ[entryI] = value.depositedEnergyJ;
        result.particleReflectedEnergyJ[entryI] = value.reflectedEnergyJ;
    }
    const bool split=dict.found("particleLensEnergyByFaceJ");
    if(split!=dict.found("particleReboundEnergyByFaceJ"))
        stateError("incomplete split contact outputs in "+pathText(path));
    if(split){
        result.reboundOutputJ=Foam::scalarField(dict.lookup("particleReboundEnergyByFaceJ"));
        result.lensOutputJ=Foam::scalarField(dict.lookup("particleLensEnergyByFaceJ"));
        if(result.reboundOutputJ.size()!=nEntries||result.lensOutputJ.size()!=nEntries)
            stateError("invalid split contact output size in "+pathText(path));
    }else{
        result.reboundOutputJ=result.particleReflectedEnergyJ;
        result.lensOutputJ.setSize(nEntries,scalar(0));
    }
    return result;
}

ThermalExchangeRestartState readRestartState(const fileName& timeDirectory)
{
    const fileName path = timeDirectory/ThermalRestartPreflight::stateObjectName();
    return ThermalRestartPreflight::stateFromDictionary(readDictionaryFile(path), path);
}

}

Foam::gpuThermal::ThermalExchangeStateError::ThermalExchangeStateError
(
    const std::string& message
)
:
    std::runtime_error(message)
{}

Foam::gpuThermal::ThermalExchangeWriteEventStateMachine::
ThermalExchangeWriteEventStateMachine
(
    const ThermalExchangeRestartState& committedState
)
:
    committedState_(committedState),
    pendingExchange_(false),
    pendingDecision_()
{}

const Foam::gpuThermal::ThermalExchangeRestartState&
Foam::gpuThermal::ThermalExchangeWriteEventStateMachine::committedState() const
{
    return committedState_;
}

bool Foam::gpuThermal::ThermalExchangeWriteEventStateMachine::
hasPendingExchange() const
{
    return pendingExchange_;
}

Foam::gpuThermal::ThermalExchangeWriteDecision
Foam::gpuThermal::ThermalExchangeWriteEventStateMachine::prepareWriteEvent
(
    const bool writeTime,
    const label timeIndex,
    const scalar simulationTimeS
)
{
    ThermalExchangeWriteDecision decision;
    decision.exchangeSequence = committedState_.exchangeSequence;
    decision.timeIndex = timeIndex;
    decision.simulationTimeS = simulationTimeS;

    if (!writeTime)
    {
        return decision;
    }
    const scalar deltaT = simulationTimeS - committedState_.completedSimulationTimeS;
    if (deltaT == scalar(0))
    {
        return decision;
    }

    decision.exchangeRequired = true;
    decision.exchangeSequence = committedState_.exchangeSequence + 1;
    decision.deltaTExchangeS = deltaT;
    pendingDecision_ = decision;
    pendingExchange_ = true;
    return decision;
}

void Foam::gpuThermal::ThermalExchangeWriteEventStateMachine::
cancelPreparedExchange()
{
    pendingExchange_ = false;
    pendingDecision_ = ThermalExchangeWriteDecision();
}

void Foam::gpuThermal::ThermalExchangeWriteEventStateMachine::
commitPreparedExchange
(
    const ThermalExchangeRestartState& completedState
)
{
    committedState_ = completedState;
    pendingExchange_ = false;
    pendingDecision_ = ThermalExchangeWriteDecision();
}

const Foam::word& Foam::gpuThermal::ThermalRestartPreflight::stateObjectName()
{
    static const word name("thermalExchangeState");
    return name;
}

const Foam::fileName&
Foam::gpuThermal::ThermalRestartPreflight::pendingWallEnergyObjectName()
{
    static const fileName name("gpuPendingWallEnergyLedgers.dat");
    return name;
}

Foam::gpuThermal::ThermalExchangeRestartState
Foam::gpuThermal::ThermalRestartPreflight::validateBeforeResidentInitialise
(
    const Time& runTime,
    const fvMesh& fluidMesh
)
{
    ThermalExchangeRestartState state = readRestartState(runTime.timePath());



    if (!state.initialState)
    {
        for (const word& name : Foam::wordList
        {
            "gpuResidentStrictParticles.dat", "gpuResidentStrictEpsGPrev.dat",
            "gpuResidentStrictSourceResidual.dat"
        })
        {
            if (!isFile(runTime.timePath()/name))
            {
                stateError("missing restart file " + pathText(runTime.timePath()/name));
            }
        }
    }
    if (!state.initialState)
    {
        const fileName fluidDirectory = fluidMesh.name() == fvMesh::defaultRegion
          ? runTime.timePath() : runTime.timePath()/fluidMesh.name();



        for (const word& name : Foam::wordList{"rho", "rhoU", "rhoE"})
        {
            if (!isFile(fluidDirectory/name))
                stateError("missing restart file " + pathText(fluidDirectory/name));
        }
    }
    state.completedTimeIndex = runTime.timeIndex();
    return state;
}

Foam::gpuThermal::PendingWallEnergyLedgerSnapshot
Foam::gpuThermal::ThermalRestartPreflight::readPendingWallEnergyLedgers
(
    const fileName& timeDirectory,
    const scalar checkpointSimulationTimeS,
    const scalar completedExchangeSimulationTimeS,
    const label nMeshFaces
)
{
    return readPendingWallEnergyLedgersImpl
    (
        timeDirectory,
        checkpointSimulationTimeS,
        completedExchangeSimulationTimeS,
        nMeshFaces
    );
}

Foam::dictionary Foam::gpuThermal::ThermalRestartPreflight::stateDictionary
(
    const ThermalExchangeRestartState& state
)
{
    dictionary result;
    result.add("initialState", word(state.initialState ? "true" : "false"));
    result.add("exchangeSequence", Foam::string(std::to_string(state.exchangeSequence)));
    result.add("completedTimeIndex", state.completedTimeIndex);
    result.add("completedSimulationTimeS", state.completedSimulationTimeS);
    result.add("completedRadiationSimulationTimeS", state.completedRadiationSimulationTimeS);
    result.add("previousExchangeSimulationTimeS", state.previousExchangeSimulationTimeS);
    result.add("gasWallLedgerConsumed", Foam::Switch(state.gasWallLedgerConsumed));
    result.add("particleWallLedgerConsumed", Foam::Switch(state.particleWallLedgerConsumed));
    result.add("particleRadiationApplied", Foam::Switch(state.particleRadiationApplied));
    result.add("solidStateUpdated", Foam::Switch(state.solidStateUpdated));
    result.add("wallTemperatureUploaded", Foam::Switch(state.wallTemperatureUploaded));
    result.add("particleMomentsRebuilt", Foam::Switch(state.particleMomentsRebuilt));
    return result;
}

Foam::gpuThermal::ThermalExchangeRestartState
Foam::gpuThermal::ThermalRestartPreflight::stateFromDictionary
(
    const dictionary& dict,
    const fileName& sourceName
)
{
    for (const word& key : Foam::wordList
    {
        "initialState", "exchangeSequence", "completedSimulationTimeS"
    })
    {
        requireEntry(dict, key, sourceName);
    }
    ThermalExchangeRestartState state;


    state.initialState = bool(dict.lookup<Foam::Switch>("initialState", false, false));
    state.exchangeSequence = parseSequence(dict, sourceName);
    state.completedTimeIndex = dict.lookupOrDefault<label>("completedTimeIndex", 0);
    state.completedSimulationTimeS = dict.lookup<scalar>("completedSimulationTimeS", false, false);
    state.completedRadiationSimulationTimeS = dict.lookupOrDefault<scalar>
        ("completedRadiationSimulationTimeS", state.completedSimulationTimeS);
    state.previousExchangeSimulationTimeS = dict.lookupOrDefault<scalar>
        ("previousExchangeSimulationTimeS", state.completedSimulationTimeS);
    state.gasWallLedgerConsumed = bool(dict.lookupOrDefault<Foam::Switch>("gasWallLedgerConsumed", false));
    state.particleWallLedgerConsumed = bool(dict.lookupOrDefault<Foam::Switch>("particleWallLedgerConsumed", false));
    state.particleRadiationApplied = bool(dict.lookupOrDefault<Foam::Switch>("particleRadiationApplied", false));
    state.solidStateUpdated = bool(dict.lookupOrDefault<Foam::Switch>("solidStateUpdated", false));
    state.wallTemperatureUploaded = bool(dict.lookupOrDefault<Foam::Switch>("wallTemperatureUploaded", false));
    state.particleMomentsRebuilt = bool(dict.lookupOrDefault<Foam::Switch>("particleMomentsRebuilt", false));
    return state;
}

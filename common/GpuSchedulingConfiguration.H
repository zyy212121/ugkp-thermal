#ifndef GpuSchedulingConfiguration_H
#define GpuSchedulingConfiguration_H

#include "fvCFD.H"
#include <cmath>
#include "gpu/WorkPlan.H"

namespace Foam
{

enum class GpuHeavyReductionMode : label
{
    disabled = 0,
    enabled = 1
};

enum class GpuCsrLevel : label
{
    L0 = 0,
    L1 = 1,
    L2 = 2
};

enum class GpuBoundaryFaceLevel : label
{
    B0 = 0,
    B1 = 1,
    B2 = 2
};

struct GpuSchedulingConfiguration
{
    bool pureGasOnly = false;
    label particleCapacity = 1000000;
    label maxFaceWalkHops = 32;
    label courantUpdateInterval = 1000;
    scalar maxDeltaTGrowth = 1.05;
    GpuCsrLevel csrLevel = GpuCsrLevel::L1;
    GpuBoundaryFaceLevel boundaryFaceLevel = GpuBoundaryFaceLevel::B1;
    bool csrCellLocalPath = true;
    GpuHeavyReductionMode heavyReductionMode =
        GpuHeavyReductionMode::disabled;
    label particleBlockThreads = 128;
    label reductionBlockThreads = 128;
    bool warpAggregatedBinning = true;
    bool splitPreDirectory = true;
};

inline bool validGpuBlockThreads(const label value)
{
    return value == 32 || value == 64 || value == 128 || value == 256;
}

inline const char* gpuCsrLevelName(const GpuCsrLevel level)
{
    switch (level)
    {
        case GpuCsrLevel::L0: return "L0";
        case GpuCsrLevel::L1: return "L1";
        case GpuCsrLevel::L2: return "L2";
    }
    return "?";
}

inline const char* gpuBoundaryFaceLevelName(const GpuBoundaryFaceLevel level)
{
    switch (level)
    {
        case GpuBoundaryFaceLevel::B0: return "B0";
        case GpuBoundaryFaceLevel::B1: return "B1";
        case GpuBoundaryFaceLevel::B2: return "B2";
    }
    return "?";
}

inline GpuCsrLevel parseGpuCsrLevel(const word& value, const word& keyName)
{
    if (value == "L0") return GpuCsrLevel::L0;
    if (value == "L1") return GpuCsrLevel::L1;
    if (value == "L2") return GpuCsrLevel::L2;
    if (value == "auto")
    {
        FatalErrorInFunction
            << "schedulingProperties: " << keyName << " auto was retired "
            << "(the archived implementation is in legacy/auto-csr). Use L2 "
            << "for heavy-cell task reduction, or L1." << exit(FatalError);
    }
    FatalErrorInFunction
        << "schedulingProperties: invalid " << keyName << " '" << value
        << "'. Valid values are L0, L1, L2." << exit(FatalError);
    return GpuCsrLevel::L0;
}

inline GpuBoundaryFaceLevel parseGpuBoundaryFaceLevel(const word& value)
{
    if (value == "B0") return GpuBoundaryFaceLevel::B0;
    if (value == "B1") return GpuBoundaryFaceLevel::B1;
    if (value == "B2") return GpuBoundaryFaceLevel::B2;
    FatalErrorInFunction
        << "schedulingProperties: invalid workDistribution/boundaryFace '"
        << value << "'. Valid values are B0, B1, B2." << exit(FatalError);
    return GpuBoundaryFaceLevel::B0;
}

inline void readGpuWorkDistribution
(
    const dictionary& properties,
    GpuCsrLevel& gasCell,
    GpuBoundaryFaceLevel& boundaryFace
)
{
    const label schemaVersion =
        properties.lookupOrDefault<label>("schemaVersion", 1);
    if (schemaVersion != 1 && schemaVersion != 2)
    {
        FatalErrorInFunction
            << "schedulingProperties: unsupported schemaVersion "
            << schemaVersion << ". Supported versions are 1 and 2."
            << exit(FatalError);
    }

    static const char* removedKeys[] =
    {
        "gpuCsrCellLocalPath",
        "gpuCsrHeavyReduction",
        "gpuCsrWarpAggregatedBinning",
        "gpuCsrSplitPreDirectory"
    };
    for (const char* key : removedKeys)
    {
        if (properties.found(key))
        {
            FatalErrorInFunction
                << "schedulingProperties: '" << key << "' was removed; the "
                << "sub-switches follow workDistribution/gasCell. Delete it "
                << "or run tool/migrate_scheduling_properties.py."
                << exit(FatalError);
        }
    }
    if (properties.found("gpuCsrHeavyReductionAutoInterval"))
    {
        FatalErrorInFunction
            << "schedulingProperties: gpuCsrHeavyReductionAutoInterval "
            << "belonged to the retired gasCell auto level (legacy/auto-csr). "
            << "Delete it." << exit(FatalError);
    }

    const bool hasAlias = properties.found("gpuCsrLevel");
    const bool hasWorkDistribution = properties.isDict("workDistribution");
    if (properties.found("workDistribution") && !hasWorkDistribution)
    {
        FatalErrorInFunction
            << "schedulingProperties: workDistribution must be a dictionary."
            << exit(FatalError);
    }
    if (hasWorkDistribution && schemaVersion != 2)
    {
        FatalErrorInFunction
            << "schedulingProperties: workDistribution requires "
            << "schemaVersion 2." << exit(FatalError);
    }

    gasCell = GpuCsrLevel::L1;
    boundaryFace = GpuBoundaryFaceLevel::B1;
    word source = "default";
    bool gasCellGiven = false;

    if (hasWorkDistribution)
    {
        const dictionary& wd = properties.subDict("workDistribution");
        forAllConstIter(dictionary, wd, iter)
        {
            const word& key = iter().keyword();
            if (key != "gasCell" && key != "boundaryFace")
            {
                FatalErrorInFunction
                    << "schedulingProperties: unknown entry workDistribution/"
                    << key << ". Valid entries are gasCell and boundaryFace."
                    << exit(FatalError);
            }
        }
        if (wd.found("gasCell"))
        {
            gasCellGiven = true;
            gasCell = parseGpuCsrLevel
            (
                wd.lookup<word>("gasCell"), "workDistribution/gasCell"
            );
        }
        if (wd.found("boundaryFace"))
        {
            boundaryFace =
                parseGpuBoundaryFaceLevel(wd.lookup<word>("boundaryFace"));
        }
        source = "schedulingProperties v2";
    }

    if (hasAlias)
    {
        const GpuCsrLevel aliasLevel = parseGpuCsrLevel
        (
            properties.lookup<word>("gpuCsrLevel"), "gpuCsrLevel"
        );
        if (gasCellGiven && aliasLevel != gasCell)
        {
            FatalErrorInFunction
                << "schedulingProperties: gpuCsrLevel "
                << gpuCsrLevelName(aliasLevel)
                << " conflicts with workDistribution/gasCell "
                << gpuCsrLevelName(gasCell)
                << ". Remove the deprecated gpuCsrLevel." << exit(FatalError);
        }
        gasCell = aliasLevel;
        WarningInFunction
            << "schedulingProperties: gpuCsrLevel is deprecated; use "
            << "workDistribution { gasCell " << gpuCsrLevelName(aliasLevel)
            << "; } with schemaVersion 2." << endl;
        if (!hasWorkDistribution)
        {
            source = "schedulingProperties v1 gpuCsrLevel";
        }
    }

    if (gasCell == GpuCsrLevel::L0)
    {
        WarningInFunction
            << "schedulingProperties: gasCell L0 is the reference path "
            << "(per-particle atomic scatter). It is kept for comparison; "
            << "the default is L1." << endl;
    }
    if (boundaryFace == GpuBoundaryFaceLevel::B0)
    {
        WarningInFunction
            << "schedulingProperties: boundaryFace B0 is the reference path "
            << "(per-row linked lists walked by one thread). It is kept for "
            << "comparison; the default is B1." << endl;
    }

    Info<< "Work distribution: gasCell=" << gpuCsrLevelName(gasCell)
        << " boundaryFace=" << gpuBoundaryFaceLevelName(boundaryFace)
        << " (" << source << ")" << endl;
}

inline GpuSchedulingConfiguration readGpuSchedulingConfiguration
(
    const dictionary& properties,
    const label trackingMaxFaceWalkHops = 32,
    const bool gasOnlyApplication = false
)
{
    GpuSchedulingConfiguration value;
    value.pureGasOnly = gasOnlyApplication ||
        properties.lookupOrDefault<bool>("gpuResidentPureGasOnly", false);
    if (!gasOnlyApplication)
        value.particleCapacity = properties.lookupOrDefault<label>("gpuResidentParticleCapacity", value.particleCapacity);
    value.maxFaceWalkHops = trackingMaxFaceWalkHops;

    readGpuWorkDistribution(properties, value.csrLevel, value.boundaryFaceLevel);
    value.csrCellLocalPath = value.csrLevel != GpuCsrLevel::L0;
    value.warpAggregatedBinning = value.csrLevel != GpuCsrLevel::L0;
    value.splitPreDirectory = value.csrLevel != GpuCsrLevel::L0;
    if (value.csrLevel == GpuCsrLevel::L2)
    {
        value.heavyReductionMode = GpuHeavyReductionMode::enabled;
    }

    const auto readBlock = [&](const word& key, const label fallback, const bool restricted = false)
    {
        const label threads = properties.lookupOrDefault<label>(key, fallback);
        if (threads < 1 || threads > 1024 || (restricted && !validGpuBlockThreads(threads)))
        {
            FatalIOErrorInFunction(properties)
                << "Invalid " << key << " " << threads
                << (restricted ? ". Supported block sizes are 32, 64, 128 and 256."
                               : ". The block size must be between 1 and 1024.")
                << exit(FatalIOError);
        }
        return threads;
    };
    auto& plan=ugkp::gpu::workPlan();
    plan.cellBlockThreads=readBlock("gpuCellBlockThreads",128);
    plan.faceBlockThreads=readBlock("gpuFaceBlockThreads",128);
    plan.sparseBlockThreads=readBlock("gpuSparseBlockThreads",128);
    plan.radiationBlockThreads=readBlock("gpuRadiationBlockThreads",128);
    plan.thermalBlockThreads=readBlock("gpuThermalBlockThreads",128);
    plan.materialBlockThreads=readBlock("gpuMaterialBlockThreads",128);
    plan.coldWallBlockThreads=readBlock("gpuColdWallBlockThreads",128);
    if(!value.pureGasOnly && plan.coldWallBlockThreads%8)
    {
        FatalIOErrorInFunction(properties)
            << "gpuColdWallBlockThreads must be a positive multiple of 8"
            << exit(FatalIOError);
    }
    plan.contactBlockThreads=readBlock("gpuContactBlockThreads",256);
    if
    (
        plan.contactBlockThreads != 64 && plan.contactBlockThreads != 128
     && plan.contactBlockThreads != 256
    )
    {
        FatalErrorInFunction
            << "schedulingProperties: gpuContactBlockThreads "
            << plan.contactBlockThreads << " is not supported. Valid values "
            << "are 64, 128 and 256 (groups of eight lanes; the kernel carries no "
            << "register cap, so a block above 256 threads is not launchable "
            << "in general)." << exit(FatalError);
    }
    plan.boundaryFaceLevel=static_cast<int>(value.boundaryFaceLevel);
    value.particleBlockThreads =
        readBlock("gpuParticleBlockThreads", 128, true);
    value.reductionBlockThreads =
        readBlock("gpuReductionBlockThreads", 128, true);

    plan.particleBlockThreads=value.particleBlockThreads;
    plan.reductionBlockThreads=value.reductionBlockThreads;
    return value;
}

inline GpuSchedulingConfiguration readGasOnlySchedulingConfiguration(const dictionary& properties)
{
    return readGpuSchedulingConfiguration(properties,GpuSchedulingConfiguration{}.maxFaceWalkHops,true);
}


}

#endif

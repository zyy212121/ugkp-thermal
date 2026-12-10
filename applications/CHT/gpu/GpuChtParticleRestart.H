#ifndef GpuFshParticleRestart_H
#define GpuFshParticleRestart_H

#include <algorithm>
#include "../../../common/GpuThermalParticleRestartCodec.H"
#include "../../../common/GpuParticleCaloric.H"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <iostream>
#include <string>
#include <sstream>
#include <string_view>
#include "../../../common/PrecisionBuild.H"
#include <limits>
#include <ostream>
#include <vector>
#include <stdexcept>

namespace Foam
{
namespace gpuFshRestart
{

static const char* const formatName = "UGKP_FSH_PARTICLES_SCHEMA6_BIN";
static const char* const schema5FormatName = "UGKP_FSH_PARTICLES_SCHEMA5_BIN";
static const char* const schema4FormatName = "UGKP_FSH_PARTICLES_SCHEMA4_BIN";
static const char* const schema3FormatName = "UGKP_FSH_PARTICLES_SCHEMA3_BIN";
static const char* const schema2FormatName = "UGKP_FSH_PARTICLES_SCHEMA2_BIN";
static const char* const legacyFormatName = "UGKP_FSH_PARTICLES_SCHEMA1_BIN";
static constexpr std::uint32_t maximumChunkParticles = 262144u;

struct ConstView
{
    std::size_t count;
    const double* px;
    const double* py;
    const double* pz;
    const double* pux;
    const double* puy;
    const double* puz;
    const double* pT;
    const double* pTheta;
    const double* pd;
    const double* pm;
    const std::int32_t* pCellId;
    const std::int32_t* pStatus;
    const std::uint64_t* pRng;
    const std::uint64_t* pOrigId;
    const std::uint8_t* pStuck;
    const std::int32_t* pStuckFaceId;
    const double* pDepositionArea;
    const double* pContactDuration;
    const double* pContactMaximumArea;
    const double* pContactPeakFraction;
    const double* pColdNodeSpecificEnthalpy;
    const double* pColdRingSolidMass;
    const double* pColdFrozenArea;
    const double* pColdContactAge;
    const float* pCold2DNodeSpecificEnthalpy;
    const double* pCold2DRingContactAge;
    const double* pCold2DFrozenArea;
    const double* puxOld;
    const double* puyOld;
    const double* puzOld;
    const double* pThermalEnthalpyResidual = nullptr;
    const double* pColdEnthalpyDatum = nullptr;
    const double* pColdProfileRemainder = nullptr;
};

struct MutableView
{
    std::size_t count;
    double* px;
    double* py;
    double* pz;
    double* pux;
    double* puy;
    double* puz;
    double* pT;
    double* pTheta;
    double* pd;
    double* pm;
    std::int32_t* pCellId;
    std::int32_t* pStatus;
    std::uint64_t* pRng;
    std::uint64_t* pOrigId;
    std::uint8_t* pStuck;
    std::int32_t* pStuckFaceId;
    double* pDepositionArea;
    double* pContactDuration;
    double* pContactMaximumArea;
    double* pContactPeakFraction;
    double* pColdNodeSpecificEnthalpy;
    double* pColdRingSolidMass;
    double* pColdFrozenArea;
    double* pColdContactAge;
    float* pCold2DNodeSpecificEnthalpy;
    double* pCold2DRingContactAge;
    double* pCold2DFrozenArea;
    double* puxOld;
    double* puyOld;
    double* puzOld;
    double* pThermalEnthalpyResidual = nullptr;
    double* pColdEnthalpyDatum = nullptr;
    double* pColdProfileRemainder = nullptr;
};

static constexpr std::size_t coldWallAxialNodeCount = 8u;
static constexpr std::size_t coldWallRadialRingCount = 8u;
static constexpr std::size_t coldWall2DRadialNodeCount = 8u;
static constexpr std::size_t coldWall2DAxialNodeCount = 8u;
static constexpr std::size_t coldWall2DNodeCount =
    coldWall2DRadialNodeCount*coldWall2DAxialNodeCount;

inline void clearColdWall2DRange
(
    const MutableView& v,
    const std::size_t begin,
    const std::size_t count
)
{
    std::fill
    (
        v.pCold2DNodeSpecificEnthalpy + begin*coldWall2DNodeCount,
        v.pCold2DNodeSpecificEnthalpy + (begin + count)*coldWall2DNodeCount,
        0.0f
    );
    std::fill
    (
        v.pCold2DRingContactAge + begin*coldWall2DRadialNodeCount,
        v.pCold2DRingContactAge
          + (begin + count)*coldWall2DRadialNodeCount,
        0.0f
    );
    std::fill
    (
        v.pCold2DFrozenArea + begin,
        v.pCold2DFrozenArea + begin + count,
        0.0f
    );
}

template<class T>
inline void readArray
(
    std::istream& is,
    T* values,
    const std::size_t begin,
    const std::size_t count
)
{
    if (count == 0u)
    {
        return;
    }
    gpuThermalRestart::readArray(is, values, begin, count);
}

template<class Disk, class Memory>
inline void readConvertedArray(std::istream& is, Memory* values, std::size_t begin, std::size_t count)
{
    std::vector<Disk> staging(count);
    readArray(is, staging.data(), 0u, count);
    for (std::size_t i=0; i<count; ++i) values[begin+i] = static_cast<Memory>(staging[i]);
}
inline void readV1Payload
(
    std::istream& is,
    const std::uint32_t declaredMaximumChunk,
    const MutableView& v
)
{
    (void)declaredMaximumChunk;

    char separator = '\0';
    is.get(separator);
    if (separator == '\r')
    {
        is.get(separator);
    }
    if (separator != '\n')
    {
        throw std::runtime_error("invalid UGKP FSH restart header terminator");
    }

    std::size_t begin = 0u;
    while (begin < v.count)
    {
        std::uint32_t chunk = 0u;
        readArray(is, &chunk, 0u, 1u);
        if
        (
            chunk == 0u

         || static_cast<std::size_t>(chunk) > v.count - begin
        )
        {
            throw std::runtime_error("invalid UGKP FSH restart chunk size");
        }
        readArray(is, v.px, begin, chunk);
        readArray(is, v.py, begin, chunk);
        readArray(is, v.pz, begin, chunk);
        readArray(is, v.pux, begin, chunk);
        readArray(is, v.puy, begin, chunk);
        readArray(is, v.puz, begin, chunk);
        readArray(is, v.pT, begin, chunk);
        readArray(is, v.pTheta, begin, chunk);
        readArray(is, v.pd, begin, chunk);
        readArray(is, v.pm, begin, chunk);
        readArray(is, v.pCellId, begin, chunk);
        readArray(is, v.pStatus, begin, chunk);
        readArray(is, v.pRng, begin, chunk);
        readArray(is, v.pOrigId, begin, chunk);
        readArray(is, v.pStuck, begin, chunk);
        readArray(is, v.pStuckFaceId, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pDepositionArea, begin, chunk);
        std::fill
        (
            v.pContactDuration + begin,
            v.pContactDuration + begin + chunk,
            0.0f
        );
        std::fill
        (
            v.pContactMaximumArea + begin,
            v.pContactMaximumArea + begin + chunk,
            0.0f
        );
        std::fill
        (
            v.pContactPeakFraction + begin,
            v.pContactPeakFraction + begin + chunk,
            0.0f
        );
        std::fill
        (
            v.pColdNodeSpecificEnthalpy + begin*coldWallAxialNodeCount,
            v.pColdNodeSpecificEnthalpy
              + (begin + chunk)*coldWallAxialNodeCount,
            0.0f
        );
        std::fill
        (
            v.pColdRingSolidMass + begin*coldWallRadialRingCount,
            v.pColdRingSolidMass
              + (begin + chunk)*coldWallRadialRingCount,
            0.0f
        );
        std::fill
        (
            v.pColdFrozenArea + begin,
            v.pColdFrozenArea + begin + chunk,
            0.0f
        );
        std::fill
        (
            v.pColdContactAge + begin,
            v.pColdContactAge + begin + chunk,
            0.0f
        );
        clearColdWall2DRange(v, begin, chunk);
        begin += chunk;
    }

}

inline void readV2Payload
(
    std::istream& is,
    const std::uint32_t declaredMaximumChunk,
    const MutableView& v
)
{
    (void)declaredMaximumChunk;
    char separator = '\0';
    is.get(separator);
    if (separator == '\r') is.get(separator);
    if (separator != '\n')
    {
        throw std::runtime_error("invalid gasUGKP5 FSH restart header terminator");
    }
    std::size_t begin = 0u;
    while (begin < v.count)
    {
        std::uint32_t chunk = 0u;
        readArray(is, &chunk, 0u, 1u);
        if
        (
            chunk == 0u
         || static_cast<std::size_t>(chunk) > v.count - begin
        )
        {
            throw std::runtime_error("invalid gasUGKP5 FSH restart chunk size");
        }
        readArray(is, v.px, begin, chunk);
        readArray(is, v.py, begin, chunk);
        readArray(is, v.pz, begin, chunk);
        readArray(is, v.pux, begin, chunk);
        readArray(is, v.puy, begin, chunk);
        readArray(is, v.puz, begin, chunk);
        readArray(is, v.pT, begin, chunk);
        readArray(is, v.pTheta, begin, chunk);
        readArray(is, v.pd, begin, chunk);
        readArray(is, v.pm, begin, chunk);
        readArray(is, v.pCellId, begin, chunk);
        readArray(is, v.pStatus, begin, chunk);
        readArray(is, v.pRng, begin, chunk);
        readArray(is, v.pOrigId, begin, chunk);
        readArray(is, v.pStuck, begin, chunk);
        readArray(is, v.pStuckFaceId, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pDepositionArea, begin, chunk);
        readConvertedArray<float>(is, v.pContactDuration, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactMaximumArea, begin, chunk);
        for (std::size_t i = begin; i < begin + chunk; ++i)
        {
            v.pContactPeakFraction[i] =
                v.pStuck[i] == 2u || v.pStuck[i] == 3u ? 0.5f : 0.0f;
        }
        std::fill
        (
            v.pColdNodeSpecificEnthalpy + begin*coldWallAxialNodeCount,
            v.pColdNodeSpecificEnthalpy
              + (begin + chunk)*coldWallAxialNodeCount,
            0.0f
        );
        std::fill
        (
            v.pColdRingSolidMass + begin*coldWallRadialRingCount,
            v.pColdRingSolidMass
              + (begin + chunk)*coldWallRadialRingCount,
            0.0f
        );
        std::fill
        (
            v.pColdFrozenArea + begin,
            v.pColdFrozenArea + begin + chunk,
            0.0f
        );
        std::fill
        (
            v.pColdContactAge + begin,
            v.pColdContactAge + begin + chunk,
            0.0f
        );
        clearColdWall2DRange(v, begin, chunk);
        begin += chunk;
    }
}

inline void readV3Payload
(
    std::istream& is,
    const std::uint32_t declaredMaximumChunk,
    const MutableView& v
)
{
    (void)declaredMaximumChunk;
    char separator = '\0';
    is.get(separator);
    if (separator == '\r') is.get(separator);
    if (separator != '\n')
    {
        throw std::runtime_error("invalid UGKP FSH schema-3 restart header terminator");
    }
    std::size_t begin = 0u;
    while (begin < v.count)
    {
        std::uint32_t chunk = 0u;
        readArray(is, &chunk, 0u, 1u);
        if
        (
            chunk == 0u
         || static_cast<std::size_t>(chunk) > v.count - begin
        )
        {
            throw std::runtime_error("invalid UGKP FSH schema-3 restart chunk size");
        }
        readArray(is, v.px, begin, chunk);
        readArray(is, v.py, begin, chunk);
        readArray(is, v.pz, begin, chunk);
        readArray(is, v.pux, begin, chunk);
        readArray(is, v.puy, begin, chunk);
        readArray(is, v.puz, begin, chunk);
        readArray(is, v.pT, begin, chunk);
        readArray(is, v.pTheta, begin, chunk);
        readArray(is, v.pd, begin, chunk);
        readArray(is, v.pm, begin, chunk);
        readArray(is, v.pCellId, begin, chunk);
        readArray(is, v.pStatus, begin, chunk);
        readArray(is, v.pRng, begin, chunk);
        readArray(is, v.pOrigId, begin, chunk);
        readArray(is, v.pStuck, begin, chunk);
        readArray(is, v.pStuckFaceId, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pDepositionArea, begin, chunk);
        readConvertedArray<float>(is, v.pContactDuration, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactMaximumArea, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactPeakFraction, begin, chunk);
        std::fill
        (
            v.pColdNodeSpecificEnthalpy + begin*coldWallAxialNodeCount,
            v.pColdNodeSpecificEnthalpy
              + (begin + chunk)*coldWallAxialNodeCount,
            0.0f
        );
        std::fill
        (
            v.pColdRingSolidMass + begin*coldWallRadialRingCount,
            v.pColdRingSolidMass
              + (begin + chunk)*coldWallRadialRingCount,
            0.0f
        );
        std::fill
        (
            v.pColdFrozenArea + begin,
            v.pColdFrozenArea + begin + chunk,
            0.0f
        );
        std::fill
        (
            v.pColdContactAge + begin,
            v.pColdContactAge + begin + chunk,
            0.0f
        );
        clearColdWall2DRange(v, begin, chunk);
        begin += chunk;
    }
}

inline void readV4Payload
(
    std::istream& is,
    const std::uint32_t declaredMaximumChunk,
    const MutableView& v
)
{
    (void)declaredMaximumChunk;
    char separator = '\0';
    is.get(separator);
    if (separator == '\r') is.get(separator);
    if (separator != '\n')
    {
        throw std::runtime_error("invalid UGKP FSH schema-4 restart header terminator");
    }
    std::size_t begin = 0u;
    while (begin < v.count)
    {
        std::uint32_t chunk = 0u;
        readArray(is, &chunk, 0u, 1u);
        if
        (
            chunk == 0u
         || static_cast<std::size_t>(chunk) > v.count - begin
        )
        {
            throw std::runtime_error("invalid UGKP FSH schema-4 restart chunk size");
        }
        readArray(is, v.px, begin, chunk);
        readArray(is, v.py, begin, chunk);
        readArray(is, v.pz, begin, chunk);
        readArray(is, v.pux, begin, chunk);
        readArray(is, v.puy, begin, chunk);
        readArray(is, v.puz, begin, chunk);
        readArray(is, v.pT, begin, chunk);
        readArray(is, v.pTheta, begin, chunk);
        readArray(is, v.pd, begin, chunk);
        readArray(is, v.pm, begin, chunk);
        readArray(is, v.pCellId, begin, chunk);
        readArray(is, v.pStatus, begin, chunk);
        readArray(is, v.pRng, begin, chunk);
        readArray(is, v.pOrigId, begin, chunk);
        readArray(is, v.pStuck, begin, chunk);
        readArray(is, v.pStuckFaceId, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pDepositionArea, begin, chunk);
        readConvertedArray<float>(is, v.pContactDuration, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactMaximumArea, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactPeakFraction, begin, chunk);
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pColdNodeSpecificEnthalpy,
            begin*coldWallAxialNodeCount,
            chunk*coldWallAxialNodeCount
        );
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pColdRingSolidMass,
            begin*coldWallRadialRingCount,
            chunk*coldWallRadialRingCount
        );
        gpuThermalRestart::readConverted<float>(is, v.pColdFrozenArea, begin, chunk);
        readConvertedArray<float>(is, v.pColdContactAge, begin, chunk);
        clearColdWall2DRange(v, begin, chunk);
        begin += chunk;
    }
}

inline void readV5Payload
(
    std::istream& is,
    const std::uint32_t declaredMaximumChunk,
    const MutableView& v
)
{
    (void)declaredMaximumChunk;
    char separator = '\0';
    is.get(separator);
    if (separator == '\r') is.get(separator);
    if (separator != '\n')
    {
        throw std::runtime_error
        (
            "invalid UGKP FSH schema-5 restart header terminator"
        );
    }
    std::size_t begin = 0u;
    while (begin < v.count)
    {
        std::uint32_t chunk = 0u;
        readArray(is, &chunk, 0u, 1u);
        if
        (
            chunk == 0u
         || static_cast<std::size_t>(chunk) > v.count - begin
        )
        {
            throw std::runtime_error
            (
                "invalid UGKP FSH schema-5 restart chunk size"
            );
        }
        readArray(is, v.px, begin, chunk);
        readArray(is, v.py, begin, chunk);
        readArray(is, v.pz, begin, chunk);
        readArray(is, v.pux, begin, chunk);
        readArray(is, v.puy, begin, chunk);
        readArray(is, v.puz, begin, chunk);
        readArray(is, v.pT, begin, chunk);
        readArray(is, v.pTheta, begin, chunk);
        readArray(is, v.pd, begin, chunk);
        readArray(is, v.pm, begin, chunk);
        readArray(is, v.pCellId, begin, chunk);
        readArray(is, v.pStatus, begin, chunk);
        readArray(is, v.pRng, begin, chunk);
        readArray(is, v.pOrigId, begin, chunk);
        readArray(is, v.pStuck, begin, chunk);
        readArray(is, v.pStuckFaceId, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pDepositionArea, begin, chunk);
        readConvertedArray<float>(is, v.pContactDuration, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactMaximumArea, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactPeakFraction, begin, chunk);
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pColdNodeSpecificEnthalpy,
            begin*coldWallAxialNodeCount,
            chunk*coldWallAxialNodeCount
        );
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pColdRingSolidMass,
            begin*coldWallRadialRingCount,
            chunk*coldWallRadialRingCount
        );
        gpuThermalRestart::readConverted<float>(is, v.pColdFrozenArea, begin, chunk);
        readConvertedArray<float>(is, v.pColdContactAge, begin, chunk);
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pCold2DNodeSpecificEnthalpy,
            begin*coldWall2DNodeCount,
            chunk*coldWall2DNodeCount
        );
        readConvertedArray<float>
        (
            is,
            v.pCold2DRingContactAge,
            begin*coldWall2DRadialNodeCount,
            chunk*coldWall2DRadialNodeCount
        );
        gpuThermalRestart::readConverted<float>(is, v.pCold2DFrozenArea, begin, chunk);
        begin += chunk;
    }
}

inline void readV6Payload
(
    std::istream& is,
    const std::uint32_t declaredMaximumChunk,
    const MutableView& v
)
{
    (void)declaredMaximumChunk;
    char separator = '\0';
    is.get(separator);
    if (separator == '\r') is.get(separator);
    if (separator != '\n')
    {
        throw std::runtime_error
        (
            "invalid UGKP FSH schema-6 restart header terminator"
        );
    }
    std::size_t begin = 0u;
    while (begin < v.count)
    {
        std::uint32_t chunk = 0u;
        readArray(is, &chunk, 0u, 1u);
        if
        (
            chunk == 0u
         || static_cast<std::size_t>(chunk) > v.count - begin
        )
        {
            throw std::runtime_error
            (
                "invalid UGKP FSH schema-6 restart chunk size"
            );
        }
        readArray(is, v.px, begin, chunk);
        readArray(is, v.py, begin, chunk);
        readArray(is, v.pz, begin, chunk);
        readArray(is, v.pux, begin, chunk);
        readArray(is, v.puy, begin, chunk);
        readArray(is, v.puz, begin, chunk);
        readArray(is, v.pT, begin, chunk);
        readArray(is, v.pTheta, begin, chunk);
        readArray(is, v.pd, begin, chunk);
        readArray(is, v.pm, begin, chunk);
        readArray(is, v.pCellId, begin, chunk);
        readArray(is, v.pStatus, begin, chunk);
        readArray(is, v.pRng, begin, chunk);
        readArray(is, v.pOrigId, begin, chunk);
        readArray(is, v.pStuck, begin, chunk);
        readArray(is, v.pStuckFaceId, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pDepositionArea, begin, chunk);
        readArray(is, v.pContactDuration, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactMaximumArea, begin, chunk);
        gpuThermalRestart::readConverted<float>(is, v.pContactPeakFraction, begin, chunk);
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pColdNodeSpecificEnthalpy,
            begin*coldWallAxialNodeCount,
            chunk*coldWallAxialNodeCount
        );
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pColdRingSolidMass,
            begin*coldWallRadialRingCount,
            chunk*coldWallRadialRingCount
        );
        gpuThermalRestart::readConverted<float>(is, v.pColdFrozenArea, begin, chunk);
        readArray(is, v.pColdContactAge, begin, chunk);
        gpuThermalRestart::readConverted<float>
        (
            is,
            v.pCold2DNodeSpecificEnthalpy,
            begin*coldWall2DNodeCount,
            chunk*coldWall2DNodeCount
        );
        readArray
        (
            is,
            v.pCold2DRingContactAge,
            begin*coldWall2DRadialNodeCount,
            chunk*coldWall2DRadialNodeCount
        );
        gpuThermalRestart::readConverted<float>(is, v.pCold2DFrozenArea, begin, chunk);
        begin += chunk;
    }
}

static const char* const schema7FormatName = gpuThermalRestart::marker<double>();
inline void readV7Payload(std::istream& is,std::uint32_t bound,const MutableView& v)
{
    gpuThermalRestart::readPayload<double>(is,bound,v);
    if (v.pThermalEnthalpyResidual != nullptr)
        std::fill(v.pThermalEnthalpyResidual, v.pThermalEnthalpyResidual + v.count, 0.0);
}



static const char* const schema8FormatName = "UGKP_CHT_PARTICLES_SCHEMA8_THERMAL_CARRY_BIN";
inline void readV8Payload(std::istream& is, std::uint32_t bound, const MutableView& v)
{
    gpuThermalRestart::timeType<double>(v);
    (void)bound;
    char separator = 0;
    is.get(separator);
    if (separator == '\r') is.get(separator);
    if (separator != '\n') throw std::runtime_error("invalid schema8 header terminator");
    for (std::size_t begin = 0; begin < v.count;)
    {
        std::uint32_t chunk = 0;
        gpuThermalRestart::readArray(is, &chunk, 0, 1);
        if (!is.good() || !chunk || chunk > v.count - begin)
            throw std::runtime_error("invalid schema8 chunk size");
        gpuThermalRestart::wireFields<double>(v, begin, chunk, [&](auto* values, std::size_t first, std::size_t n, auto disk)
        {
            gpuThermalRestart::readConverted<decltype(disk)>(is, values, first, n);
        });
        gpuThermalRestart::readArray(is, v.pThermalEnthalpyResidual, begin, chunk);
        begin += chunk;
    }

}


static const char* const schema9FormatName = gpuThermalRestart::schema9ChtMarker;
static const char* const singleStateFormatName = "UGKP_CHT_PARTICLES_SCHEMA10_FP32_SINGLE_STATE_BIN";
static constexpr bool native32=ugkp::precision::compiledBits==32;
static const char* const currentFormatName=gpuThermalRestart::currentChtMarker;

enum class Encoding { text, text2, text3, fsh1, fsh2, fsh3, fsh4, fsh5, fsh6,
    thermal32, thermal64, carry, floatCold, single, raw64, fp64Fields, datum32, datum64, profile32, profile64, unknown };

inline std::string_view layoutSuffix(std::string_view tag)
{
    constexpr std::string_view layoutPrefix="_PARTICLES_SCHEMA";
    const auto base=tag.find(layoutPrefix);
    if(base==std::string_view::npos || tag.substr(0,5)!="UGKP_")return {};
    const auto first=base+layoutPrefix.size();
    auto end=first;
    while(end<tag.size() && tag[end]>='0' && tag[end]<='9')++end;
    return end==first ? std::string_view{} : tag.substr(end);
}
inline Encoding particleEncoding(const std::string& tag)
{
    const auto layout=layoutSuffix(tag);
    if(layout=="_NATIVE32_COLD_PROFILE_BIN")return Encoding::profile32;
    if(layout=="_NATIVE64_COLD_PROFILE_BIN")return Encoding::profile64;
    if(layout=="_NATIVE32_COLD_DATUM_BIN")return Encoding::datum32;
    if(layout=="_NATIVE64_COLD_DATUM_BIN")return Encoding::datum64;
    if(layout=="_NATIVE64_RAW_COLD_BIN")return Encoding::raw64;
    if(layout=="_NATIVE32_RAW_COLD_BIN"||layout=="_FP32_SINGLE_STATE_BIN")return Encoding::single;
    if(layout=="_FLOAT_COLD_PROFILES_BIN")return Encoding::floatCold;
    if(layout=="_THERMAL_CARRY_BIN")return Encoding::carry;
    if(layout=="_T64_BIN")return Encoding::thermal64;
    if(layout=="_T32_BIN")return Encoding::thermal32;
    if(layout=="_FP64_FIELDS_BIN")return Encoding::fp64Fields;
    if(tag==formatName)return Encoding::fsh6;
    if(tag==schema5FormatName)return Encoding::fsh5;
    if(tag==schema4FormatName)return Encoding::fsh4;
    if(tag==schema3FormatName)return Encoding::fsh3;
    if(tag==schema2FormatName)return Encoding::fsh2;
    if(tag==legacyFormatName)return Encoding::fsh1;
    if(tag=="UGKP_PARTICLES_SCHEMA2")return Encoding::text2;
    if(tag=="UGKP_PARTICLES_SCHEMA3")return Encoding::text3;
    return Encoding::unknown;
}
template<class Label> struct ParticleHeader {
    Label count=0;
    std::uint32_t chunk=0;
    Encoding encoding=Encoding::text;
    bool binary() const {return encoding!=Encoding::text && encoding!=Encoding::text2 && encoding!=Encoding::text3;}
};
template<class Label> ParticleHeader<Label> readHeader(std::istream& input)
{
    ParticleHeader<Label> header;
    std::string tag;
    if(!(input>>tag))throw std::runtime_error("missing particle restart header");
    header.encoding=particleEncoding(tag);
    if(header.encoding==Encoding::unknown){
        std::istringstream numeric(tag);
        if(!(numeric>>header.count)||!numeric.eof())
            throw std::runtime_error("cannot decode particle field layout "+tag);
        header.encoding=Encoding::text;
    }else if(!(input>>header.count))throw std::runtime_error("missing particle restart count");
    if(header.count<0)throw std::runtime_error("negative particle restart count");
    if(header.binary() && !(input>>header.chunk))throw std::runtime_error("missing binary particle chunk bound");
    return header;
}
inline bool currentPayloadLayout(const std::string& tag)
{
    const auto layout=particleEncoding(tag);
    return layout==Encoding::profile32||layout==Encoding::profile64||layout==Encoding::datum32||layout==Encoding::datum64||layout==Encoding::raw64||layout==Encoding::floatCold||layout==Encoding::single;
}
inline void readBinaryPayload(std::istream& is,std::uint32_t bound,const MutableView& v,Encoding layout)
{
    const bool withProfile=layout==Encoding::profile32 || layout==Encoding::profile64;
    if(!withProfile && v.pColdProfileRemainder)std::fill_n(v.pColdProfileRemainder,v.count,0.);
    const auto datum=[&](std::size_t begin,std::size_t count) {
        if(!v.pColdEnthalpyDatum || (withProfile&&!v.pColdProfileRemainder))
            throw std::runtime_error("missing storage for restart cold wall enthalpy history");
        gpuThermalRestart::readArray(is,v.pColdEnthalpyDatum,begin,count);
        if(withProfile)gpuThermalRestart::readArray(is,v.pColdProfileRemainder,begin,count);
        for (std::size_t i=begin; i<begin+count; ++i) {
            const double carry=withProfile?v.pColdProfileRemainder[i]:0.;
            if (!std::isfinite(carry) || (native32 && std::fabs(carry)>std::numeric_limits<float>::max()))
                throw std::runtime_error("cold-profile mean remainder is outside the compiled precision");
            const double value=v.pColdEnthalpyDatum[i];
            if (!std::isfinite(value) || (native32 && std::fabs(value)>std::numeric_limits<float>::max()))
                throw std::runtime_error("particle caloric datum is outside the compiled precision");
        }
    };
    if (layout==Encoding::profile32 || layout==Encoding::datum32)
        return gpuThermalRestart::readFloatColdChtPayload<false>(is,bound,v,datum);
    if (layout==Encoding::profile64 || layout==Encoding::datum64) {
        if(native32)return gpuThermalRestart::readNative64ChtPayload(is,bound,v,datum);
        return gpuThermalRestart::readCurrentPayload<true>(is,bound,v,datum);
    }
    if(v.pColdEnthalpyDatum)std::fill_n(v.pColdEnthalpyDatum,v.count,0.);
    switch(layout){
    case Encoding::raw64:
        if(native32)gpuThermalRestart::readNative64ChtPayload(is,bound,v);
        else gpuThermalRestart::readCurrentPayload<true>(is,bound,v);
        return;
    case Encoding::single: return gpuThermalRestart::readFloatColdChtPayload<false>(is,bound,v);
    case Encoding::floatCold: return gpuThermalRestart::readFloatColdChtPayload<true>(is,bound,v);
    case Encoding::carry: return readV8Payload(is,bound,v);
    case Encoding::thermal64: return readV7Payload(is,bound,v);
    case Encoding::thermal32:
        gpuThermalRestart::readPayload<float>(is,bound,v);
        if(v.pThermalEnthalpyResidual)std::fill_n(v.pThermalEnthalpyResidual,v.count,0.0);
        return;
    case Encoding::fp64Fields:
        gpuThermalRestart::readCurrentPayload<false,double>(is,bound,v);
        if(v.pThermalEnthalpyResidual)std::fill_n(v.pThermalEnthalpyResidual,v.count,0.0);
        return;
    case Encoding::fsh6: return readV6Payload(is,bound,v);
    case Encoding::fsh5: return readV5Payload(is,bound,v);
    case Encoding::fsh4: return readV4Payload(is,bound,v);
    case Encoding::fsh3: return readV3Payload(is,bound,v);
    case Encoding::fsh2: return readV2Payload(is,bound,v);
    case Encoding::fsh1: return readV1Payload(is,bound,v);
    default: throw std::runtime_error("missing binary particle field layout");
    }
}
inline void readTaggedPayload(std::istream& is,std::uint32_t bound,const MutableView& v,const std::string& tag)
{readBinaryPayload(is,bound,v,particleEncoding(tag));}
inline void readLegacyCarryPayload(std::istream& is,std::uint32_t bound,const MutableView& v)
{ gpuThermalRestart::readFloatColdChtPayload<true>(is,bound,v); }
inline void readSingleStatePayload(std::istream& is,std::uint32_t bound,const MutableView& v)
{ gpuThermalRestart::readFloatColdChtPayload<false>(is,bound,v); }
template<class Missing = gpuThermalRestart::MissingFieldWriter>
inline void writeCurrent(std::ostream& os,const ConstView& v,Missing missing = gpuThermalRestart::missingRestartField)
{
    if(v.pColdProfileRemainder && !v.pColdEnthalpyDatum)
        throw std::runtime_error("cold profile restart requires its energy datum");
    const char* tag = v.pColdProfileRemainder
        ? (native32 ? gpuThermalRestart::profile32ChtMarker : gpuThermalRestart::profile64ChtMarker)
        : v.pColdEnthalpyDatum
        ? (native32 ? gpuThermalRestart::datum32ChtMarker : gpuThermalRestart::datum64ChtMarker)
        : currentFormatName;
    const auto datum=[&](std::size_t begin,std::size_t count) {
        if(v.pColdEnthalpyDatum)gpuThermalRestart::writeArray(os,v.pColdEnthalpyDatum,begin,count);
        if(v.pColdProfileRemainder)gpuThermalRestart::writeArray(os,v.pColdProfileRemainder,begin,count);
    };
    if(native32)gpuThermalRestart::writeNative32Cht(os,v,missing,tag,datum);
    else gpuThermalRestart::writeCurrent<true>(os,tag,v,missing,datum);
}
inline void writeEddyHistory(std::ostream& os,std::size_t count,const double* clocks,
    std::size_t sources,const unsigned long long* serials)
{
    const std::uint64_t header[]={0x314445504b475555ULL,count,sources};
    gpuThermalRestart::writeArray(os,header,0,3);
    gpuThermalRestart::writeArray(os,clocks,0,count);
    gpuThermalRestart::writeArray(os,serials,0,sources);
}
inline void readEddyHistory(std::istream& is,std::size_t count,double* clocks,
    std::size_t sources,unsigned long long* serials)
{
    std::uint64_t header[3]{};
    gpuThermalRestart::readArray(is,header,0,3);
    if (header[0]!=0x314445504b475555ULL || header[1]!=count || header[2]!=sources)
        throw std::runtime_error("invalid particle eddy history header");
    gpuThermalRestart::readArray(is,clocks,0,count);
    gpuThermalRestart::readArray(is,serials,0,sources);
    for (std::size_t i=0;i<count;++i)
        if (!(clocks[i]>=0. && clocks[i]<0x1p64))
            throw std::runtime_error("invalid particle eddy clock");
    for (std::size_t j=0;j<sources;++j)
        if (serials[j]>(1ULL<<40)-(1ULL<<31))
            throw std::runtime_error("invalid particle injection sequence");
}

inline void readCurrentPayload(std::istream& is,std::uint32_t bound,const MutableView& v)
{ if(native32)gpuThermalRestart::readNative32ChtPayload(is,bound,v); else gpuThermalRestart::readCurrentPayload<true>(is,bound,v); }

}
}

#endif

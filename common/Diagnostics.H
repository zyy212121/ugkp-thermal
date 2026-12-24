#ifndef UGKP_DIAGNOSTICS_H
#define UGKP_DIAGNOSTICS_H

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#ifdef __CUDACC__
#include <cuda/atomic>
#define UGKP_DIAGNOSTIC_HD __host__ __device__
#else
#define UGKP_DIAGNOSTIC_HD
#endif

namespace ugkp { namespace diagnostics {

enum class Severity : std::uint32_t { Fatal = 1, Warning = 2 };
enum class Code : std::uint32_t {
    NegativeTemperature = 1, NonFinite = 2, InvalidIndex = 3,
    MissingOperator = 4, ZeroDenominator = 5, CudaRuntime = 6, InvalidPhysicalState = 7,
    InputData = 8, OutputData = 9, TrajectoryStalled = 10,
    ConservationResidual = 101, AccuracyResidual = 102, FiniteYClip = 103,
    RestartMetadata = 104, MethodFallback = 105
};
namespace Quantity {
constexpr std::uint32_t Unspecified=0, Temperature=1, MassFraction=2,
    Density=3, Pressure=4, Velocity=5, InternalEnergy=6, Index=7,
    Denominator=8, CudaStatus=9, Conservation=10, Accuracy=11, LinearSystem=12,
    HeatCapacity=13, RadiationIntensity=14;
}
enum class EntityKind : std::uint32_t { None = 0, Cell = 1, Face = 2, Particle = 3, Species = 4 };


struct Record {
    Severity severity;
    Code code;
    std::uint32_t sourceSiteId, operatorId, stageId;
    EntityKind entityKind;
    std::int64_t entityIndex;
    std::int32_t component;
    std::uint32_t metadata, quantityId;
    std::uint64_t operationSequence, instanceId;
    std::int64_t step;
    double simulationTime;
    double observed, reference, corrected;
};
struct WarningSlot {
    std::uint32_t sampleClaim, count, overflow;
    Record sample;
};
enum class WarningBucket : std::uint32_t {
    Conservation, Accuracy, MassFraction, Restart, Fallback,
    Source, Material, Transport, Phase, Direction, Intensity, Increment,
    Properties, LinearBudget, LinearStagnation, LinearSingular, LinearOther,
    Energy, Update, RepeatedEnergy, RepeatedUpdate, Temperature, EnergyTolerance,
    WallLayer,
    SstAdvanceKNegative, SstAdvanceKFloor, SstAdvanceOmegaNegative, SstAdvanceOmegaFloor,
    SstRecoverKNegative, SstRecoverKFloor, SstRecoverOmegaNegative, SstRecoverOmegaFloor,
    Count
};
constexpr std::uint32_t warningCategoryCount = static_cast<std::uint32_t>(WarningBucket::Count);

UGKP_DIAGNOSTIC_HD inline std::uint32_t warningIndex(const Record& record) {
    using B = WarningBucket;
    B bucket;
    switch (record.sourceSiteId) {
        // Never let a positive floor correction hide a negative prediction
        // (or vice versa) in the representative sample or occurrence counts.
        case 2623:
            bucket=record.component==0
                ? (record.observed<0?B::SstAdvanceKNegative:B::SstAdvanceKFloor)
                : (record.observed<0?B::SstAdvanceOmegaNegative:B::SstAdvanceOmegaFloor);
            break;
        case 2624:
            bucket=record.component==0
                ? (record.observed<0?B::SstRecoverKNegative:B::SstRecoverKFloor)
                : (record.observed<0?B::SstRecoverOmegaNegative:B::SstRecoverOmegaFloor);
            break;
        case 2433: bucket = B::WallLayer; break;
        case 34001: bucket = record.component == 1 ? B::Material : record.component == 2 ? B::Transport : B::Source; break;
        case 34002: bucket = B::Phase; break;
        case 34003: bucket = B::Direction; break;
        case 34004: bucket = B::Intensity; break;
        case 34006: bucket = B::Increment; break;
        case 34011: bucket = B::Properties; break;
        case 34013: bucket = B::LinearBudget; break;
        case 34014: bucket = B::Energy; break;
        case 34015: bucket = B::Update; break;
        case 34016: bucket = B::Temperature; break;
        case 34017: bucket = B::EnergyTolerance; break;
        case 34018: bucket = B::LinearStagnation; break;
        case 34019: bucket = B::LinearSingular; break;
        case 34024: bucket = B::LinearOther; break;
        case 34028: bucket = B::RepeatedEnergy; break;
        case 34029: bucket = B::RepeatedUpdate; break;
        default: return static_cast<std::uint32_t>(record.code) - static_cast<std::uint32_t>(Code::ConservationResidual);
    }
    return static_cast<std::uint32_t>(bucket);
}
struct DeviceContext {
    std::uint32_t fatalClaim;
    Record firstFatal;
    WarningSlot warnings[warningCategoryCount];
    std::uint64_t operationSequence, instanceId;
    std::int64_t step;
    double simulationTime;
};
static_assert(std::is_trivial<DeviceContext>::value && std::is_standard_layout<DeviceContext>::value,
              "diagnostic storage must remain transferable POD");

UGKP_DIAGNOSTIC_HD inline bool isWarning(Code code) {
    return code == Code::ConservationResidual || code == Code::AccuracyResidual
        || code == Code::FiniteYClip || code == Code::RestartMetadata || code == Code::MethodFallback;
}
UGKP_DIAGNOSTIC_HD inline Record makeRecord(
    Code code, std::uint32_t sourceSiteId = 0, std::uint32_t operatorId = 0,
    std::uint32_t stageId = 0, EntityKind entityKind = EntityKind::None,
    std::int64_t entityIndex = -1, std::int32_t component = -1,
    double observed = 0, double reference = 0, double corrected = 0, std::uint32_t quantityId = 0) {
    Record record{};
    record.severity = isWarning(code) ? Severity::Warning : Severity::Fatal;
    record.code = code; record.sourceSiteId = sourceSiteId; record.operatorId = operatorId;
    record.stageId = stageId; record.entityKind = entityKind; record.entityIndex = entityIndex;
    record.component = component; record.observed = observed;
    record.reference = reference; record.corrected = corrected; record.quantityId = quantityId;
    return record;
}


constexpr std::uint32_t explicitOperationMetadata = 0x80000000u;
constexpr std::uint32_t detailCodeMask = 0x7fffffffu;
UGKP_DIAGNOSTIC_HD inline Record withOperation(Record record, std::uint64_t sequence,
    std::int64_t step, double simulationTime) {
    record.operationSequence=sequence;record.step=step;record.simulationTime=simulationTime;
    record.metadata |= explicitOperationMetadata;return record;
}
namespace detail {
UGKP_DIAGNOSTIC_HD inline std::uint32_t read(const std::uint32_t* p) {
#ifdef __CUDA_ARCH__
    cuda::atomic_ref<std::uint32_t,cuda::thread_scope_device> flag(*const_cast<std::uint32_t*>(p));
    return flag.load(cuda::std::memory_order_relaxed);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}
UGKP_DIAGNOSTIC_HD inline std::uint32_t compareExchange(std::uint32_t* p, std::uint32_t old, std::uint32_t value) {
#ifdef __CUDA_ARCH__
    return atomicCAS(p, old, value);
#else
    __atomic_compare_exchange_n(p, &old, value, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    return old;
#endif
}
UGKP_DIAGNOSTIC_HD inline void saturatingIncrement(WarningSlot& slot,std::uint32_t amount=1) {
    std::uint32_t old = read(&slot.count);
    for (;;) {
        const bool overflow=amount>0xffffffffu-old;
        const auto next=overflow?0xffffffffu:old+amount;
        const auto seen=compareExchange(&slot.count,old,next);
        if(seen==old) {
            if(overflow) compareExchange(&slot.overflow,0u,1u);
            return;
        }
        old = seen;
    }
}
}



inline void reset(DeviceContext& context, std::uint64_t operationSequence, std::uint64_t instanceId,
    std::int64_t step = -1, double simulationTime = 0) {
    context = DeviceContext{};
    context.operationSequence = operationSequence; context.instanceId = instanceId;
    context.step = step; context.simulationTime = simulationTime;
}


UGKP_DIAGNOSTIC_HD inline void beginOperation(DeviceContext& context,
    std::uint64_t operationSequence, std::int64_t step, double simulationTime) {
    context.operationSequence = operationSequence;
    context.step = step; context.simulationTime = simulationTime;
}
UGKP_DIAGNOSTIC_HD inline bool hasFatal(const DeviceContext* context) {
    return context && detail::read(&context->fatalClaim) != 0;
}
namespace detail {
UGKP_DIAGNOSTIC_HD inline void storeWarning(DeviceContext* context, const Record& input) {
    if (!context) return;
    const std::uint32_t index = warningIndex(input);
    WarningSlot& slot = context->warnings[index];
    std::uint32_t amount=1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Combine only lanes targeting the exact same slot. Count every event
    // including partially active warps, with the original saturation rule.
    const auto mask=__match_any_sync(__activemask(),reinterpret_cast<unsigned long long>(&slot));
    const unsigned lane=(threadIdx.x+blockDim.x*(threadIdx.y+blockDim.y*threadIdx.z))&31u;
    if(lane!=unsigned(__ffs(mask)-1))return;
    amount=__popc(mask);
#endif
    detail::saturatingIncrement(slot,amount);
    if (!detail::read(&slot.sampleClaim) && detail::compareExchange(&slot.sampleClaim, 0u, 1u) == 0u) {
        Record record = input; record.severity = Severity::Warning;
        record.instanceId = context->instanceId;
        if (!(record.metadata & explicitOperationMetadata)) {
            record.operationSequence = context->operationSequence;
            record.step = context->step; record.simulationTime = context->simulationTime;
        }
        slot.sample = record;
    }
}
UGKP_DIAGNOSTIC_HD inline void storeFatal(DeviceContext* context, const Record& input) {
    if (!context) {
#ifdef __CUDA_ARCH__
        asm volatile("trap;");
#else
        std::abort();
#endif
        return;
    }
    if (detail::compareExchange(&context->fatalClaim, 0u, 1u) == 0u) {
        Record record = input; record.severity = Severity::Fatal;
        record.instanceId = context->instanceId;
        if (!(record.metadata & explicitOperationMetadata)) {
            record.operationSequence = context->operationSequence;
            record.step = context->step; record.simulationTime = context->simulationTime;
        }
        context->firstFatal = record;
    }
}
}
UGKP_DIAGNOSTIC_HD inline void recordWarning(DeviceContext* context, const Record& input) {
    if (isWarning(input.code)) detail::storeWarning(context, input);
    else detail::storeFatal(context, input);
}
UGKP_DIAGNOSTIC_HD inline void recordFatal(DeviceContext* context, const Record& input) {
    if (isWarning(input.code)) detail::storeWarning(context, input);
    else detail::storeFatal(context, input);
}
#ifdef __CUDACC__



static __global__ void beginOperationKernel(DeviceContext* context, std::uint64_t sequence,
    std::int64_t step, double simulationTime) {
    if (blockIdx.x==0 && threadIdx.x==0 && context)
        beginOperation(*context,sequence,step,simulationTime);
}


__device__ inline bool blockMayProceed(const DeviceContext* context) {
    __shared__ unsigned int stopped;
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) stopped = hasFatal(context) ? 1u : 0u;
    __syncthreads();
    return stopped == 0u;
}
#else
inline bool blockMayProceed(const DeviceContext* context) { return !hasFatal(context); }
#endif

}}
#undef UGKP_DIAGNOSTIC_HD
#endif

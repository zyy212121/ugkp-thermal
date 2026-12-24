#include "../wall/ContactLedger.cuh"
#include "ThermalEventApi.H"
#include "../gpu/WorkPlan.H"
#include "GpuWallEnergy64.H"
#include "../gpu/GpuInterfaceExchange.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <type_traits>

namespace
{
void setLastErrorText(GpuWallEnergyState* s, const char* message)
{
    if (s != nullptr && s->errorBuffer != nullptr)
        std::snprintf(s->errorBuffer, 2048, "%s", message);
}

void setLastError(GpuWallEnergyState* s, const char* name, cudaError_t error)
{
    if (s != nullptr && s->errorBuffer != nullptr)
        std::snprintf(s->errorBuffer, 2048, "%s: %s", name, cudaGetErrorString(error));
}

GpuWallEnergyState* asState(void* handle)
{
    return static_cast<GpuWallEnergyState*>(handle);
}

int validateState(GpuWallEnergyState* s, const char* name)
{
    if (s == nullptr || s->deviceState == nullptr)
    {
        setLastErrorText(s, name);
        return 1;
    }
    return 0;
}

template<class T>
void release(T*& pointer)
{
    if (pointer != nullptr) cudaFree(pointer);
    pointer = nullptr;
}

template<class T>
int allocate(GpuWallEnergyState* s, T*& pointer, size_t count, const char* name)
{
    const cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&pointer), count*sizeof(T));
    if (error == cudaSuccess) return 0;
    setLastError(s, name, error);
    return 1;
}

template<class To,class From>
int copyToDevice(GpuWallEnergyState* s,To* destination,const From* source,size_t count,const char* name)
{
    if(count==0)return 0;
    cudaError_t error;
    if constexpr(std::is_same_v<To,From>) {
        error=cudaMemcpy(destination,source,count*sizeof(To),cudaMemcpyHostToDevice);
    } else {
        std::vector<To> converted(source,source+count);
        error=cudaMemcpy(destination,converted.data(),count*sizeof(To),cudaMemcpyHostToDevice);
    }
    if(error==cudaSuccess)return 0;
    setLastError(s,name,error);
    return 1;
}

template<class To,class From>
int copyToHost(GpuWallEnergyState* s,To* destination,const From* source,size_t count,const char* name)
{
    if(count==0)return 0;
    cudaError_t error;
    if constexpr(std::is_same_v<To,From>) {
        error=cudaMemcpy(destination,source,count*sizeof(From),cudaMemcpyDeviceToHost);
    } else {
        std::vector<From> converted(count);
        error=cudaMemcpy(converted.data(),source,count*sizeof(From),cudaMemcpyDeviceToHost);
        if(error==cudaSuccess)std::copy(converted.begin(),converted.end(),destination);
    }
    if(error==cudaSuccess)return 0;
    setLastError(s,name,error);
    return 1;
}

#include "ParticleWallLedgerTransfer.inc"

int syncGasWallLedgerPointers(GpuWallEnergyState* s, const char* name)
{
    const cudaError_t error = cudaMemcpy(s->deviceState, s, sizeof(*s), cudaMemcpyHostToDevice);
    if (error == cudaSuccess) return 0;
    setLastError(s, name, error);
    return 1;
}

void releaseInterfaceExchange(GpuWallEnergyState* s)
{
    release(s->interfaceRowOffsets);
    release(s->interfaceSourceIndices);
    release(s->interfaceAreas);
    release(s->interfaceRadiationEnergy);
    release(s->interfaceCombinedEnergy);
    release(s->interfacePreview);
    release(s->particleContactOutput);
    release(s->interfaceInterval);
    release(s->interfaceEmissivityByFace);
    if(s->interfaceInputReady)cudaEventDestroy(s->interfaceInputReady);
    s->interfaceInputReady=nullptr;
    s->nInterfaceSolidFaces = 0;
}

__global__ void accumulateGasWallEnergy64Kernel
(
    GpuWallEnergy* energy,
    const GpuWallEnergy* flux,
    const int first,
    const int count,
    const GpuTime weight,
    const ugkwp::GasResidentInterval* interval
)
{
    const GpuWallEnergy dt=GpuWallEnergy(interval&&interval->active?weight*interval->dt:weight);
    const int index = blockIdx.x*blockDim.x + threadIdx.x;
    if (index < count)
    {
        const int face = first + index;
        energy[face] += dt*flux[face];
    }
}
}

int ugkpAccumulateGasWallEnergy64(GpuWallEnergyState* s, double dt, cudaStream_t stream, const ugkwp::GasResidentInterval* interval)
{
    const int count = s->nFaces - s->nInternalFaces;
    if (s->gasWallEnergy == nullptr || count <= 0) return 0;
    accumulateGasWallEnergy64Kernel<<<(count+ugkp::gpu::workPlan().faceBlockThreads-1)/ugkp::gpu::workPlan().faceBlockThreads, ugkp::gpu::workPlan().faceBlockThreads, 0, stream>>>
    (s->gasWallEnergy, s->gasWallFlux, s->nInternalFaces, count, dt, interval);
    const cudaError_t error = cudaGetLastError();
    if (error == cudaSuccess) return 0;
    setLastError(s, "accumulateGasWallEnergy64Kernel launch", error);
    return 1;
}

void ugkpReleaseGasWallEnergy64(GpuWallEnergyState* s)
{
    releaseInterfaceExchange(s);
    release(s->gasWallEnergy);
    release(s->gasWallFlux);
    release(s->boundaryAreas);
    release(s->boundaryGasFlux);
    release(s->enabledFaceIds);
    release(s->retiredFaceIds);
    s->enabledFaceCapacity = 0;
    s->nEnabledFaces = 0;
}

extern "C" int ugkwpGpuResidentStrictConfigureGasWallEnergyLedger
(
    void* handle,
    int nEnabledFaces,
    const int* enabledFaceIds,
    const double* boundaryAreas
)
{

    GpuWallEnergyState* s = asState(handle);
    if (s == nullptr || s->deviceState == nullptr)
    {
        return 1;
    }
    const size_t boundaryCount = static_cast<size_t>(s->nFaces - s->nInternalFaces);
    if
    (
        (nEnabledFaces > 0 && enabledFaceIds == nullptr)
     || (boundaryCount > 0 && boundaryAreas == nullptr)
    )
    {
        setLastErrorText(s, "missing gas-wall energy ledger face list or boundary areas");
        return 1;
    }
    if (nEnabledFaces == 0 && s->gasWallEnergy == nullptr)
    {
        return 0;
    }

    if (ugkpInvalidateGasWallEnergyGraph(handle) != 0) return 1;
    if (s->retiredFaceIds != nullptr)
    {

        if (syncGasWallLedgerPointers(s, "cudaMemcpy retry gas-wall ledger pointers") != 0)
            return 1;
        const cudaError_t error = cudaFree(s->retiredFaceIds);
        if (error != cudaSuccess)
        {
            setLastError(s, "cudaFree retired gas-wall face ids", error);
            return 1;
        }
        s->retiredFaceIds = nullptr;
    }

    if (s->gasWallEnergy != nullptr)
    {
        int* faces = s->enabledFaceIds;
        const size_t count = static_cast<size_t>(nEnabledFaces);
        const bool replaceFaces = count > s->enabledFaceCapacity;
        if (replaceFaces)
        {
            faces = nullptr;
            if (allocate(s, faces, count, "cudaMalloc replacement wall face ids") != 0)
                return 1;
        }
        if (copyToDevice(s, faces, enabledFaceIds, count, "cudaMemcpy wall face ids") != 0
            || copyToDevice(s, s->boundaryAreas, boundaryAreas, boundaryCount, "cudaMemcpy boundary areas") != 0)
        {
            if (replaceFaces)
            {

                if (cudaFree(faces) != cudaSuccess) s->retiredFaceIds = faces;
            }
            return 1;
        }
        if (replaceFaces)
        {
            s->retiredFaceIds = s->enabledFaceIds;
            s->enabledFaceIds = faces;
            s->enabledFaceCapacity = count;
        }
        s->nEnabledFaces = nEnabledFaces;
        if (syncGasWallLedgerPointers(s, "cudaMemcpy configure gas-wall energy ledger pointers") != 0)
            return 1;
        if (s->retiredFaceIds != nullptr)
        {
            const cudaError_t error = cudaFree(s->retiredFaceIds);
            if (error != cudaSuccess)
            {
                setLastError(s, "cudaFree retired gas-wall face ids", error);
                return 1;
            }
            s->retiredFaceIds = nullptr;
        }
        return 0;
    }

    GpuWallEnergy* newEnergy = nullptr;
    GpuWallEnergy* newFlux = nullptr;
    int* newFaces = nullptr;
    GpuReal* newAreas = nullptr;
    GpuWallEnergy* newBoundaryFlux = nullptr;
    const auto releaseNew = [&]()
    {
        release(newEnergy);
        release(newFlux);
        release(newFaces);
        release(newAreas);
        release(newBoundaryFlux);
    };
    if
    (
        allocate(s, newEnergy, static_cast<size_t>(s->nFaces), "cudaMalloc gas-wall energy ledger") != 0
     || allocate(s, newFlux, static_cast<size_t>(s->nFaces), "cudaMalloc wall flux") != 0
     || allocate(s, newFaces, static_cast<size_t>(nEnabledFaces), "cudaMalloc wall face ids") != 0
     || allocate(s, newAreas, boundaryCount, "cudaMalloc boundary areas") != 0
     || allocate(s, newBoundaryFlux, boundaryCount, "cudaMalloc boundary gas flux") != 0
     || copyToDevice(s, newFaces, enabledFaceIds, static_cast<size_t>(nEnabledFaces), "cudaMemcpy wall face ids") != 0
     || copyToDevice(s, newAreas, boundaryAreas, boundaryCount, "cudaMemcpy boundary areas") != 0
    )
    {
        releaseNew();
        return 1;
    }

    cudaError_t err = cudaMemset(newEnergy, 0, static_cast<size_t>(s->nFaces)*sizeof(GpuWallEnergy));
    if (err == cudaSuccess)
        err = cudaMemset(newFlux, 0, static_cast<size_t>(s->nFaces)*sizeof(GpuWallEnergy));
    if (err == cudaSuccess && boundaryCount > 0)
        err = cudaMemset(newBoundaryFlux, 0, boundaryCount*sizeof(GpuWallEnergy));
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset gas-wall energy ledger", err);
        releaseNew();
        return 1;
    }

    s->gasWallEnergy = newEnergy;
    s->gasWallFlux = newFlux;
    s->enabledFaceIds = newFaces;
    s->enabledFaceCapacity = static_cast<size_t>(nEnabledFaces);
    s->nEnabledFaces = nEnabledFaces;
    s->boundaryAreas = newAreas;
    s->boundaryGasFlux = newBoundaryFlux;
    if
    (
        syncGasWallLedgerPointers
        (
            s,
            "cudaMemcpy configure gas-wall energy ledger pointers"
        ) != 0
    )
    {

        return 1;
    }
    return 0;
}

extern "C" int ugkwpGpuResidentStrictPeekGasWallEnergy
(
    void* handle,
    int nFaces,
    double* gasWallEnergy
)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "gas-wall energy ledger peek") != 0
     || gasWallEnergy == nullptr
     || s->gasWallEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid gas-wall energy ledger peek input");
        return 1;
    }
    return copyToHost(s,
        gasWallEnergy,
        s->gasWallEnergy,
        static_cast<size_t>(nFaces),
        "cudaMemcpy gas-wall energy ledger peek"
    );
}

extern "C" int ugkwpGpuResidentStrictPeekWallEnergyLedgerRange
(
    void* handle,
    int firstFace,
    int nFaces,
    double* gasWallEnergyJ,
    double* particleDepositedWallEnergyJ,
    double* particleReflectedWallEnergyJ,
    double* reboundOutputJ,
    double* lensOutputJ
)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "pending wall-energy ledger range peek") != 0
     || gasWallEnergyJ == nullptr
     || particleDepositedWallEnergyJ == nullptr
     || particleReflectedWallEnergyJ == nullptr
     || reboundOutputJ == nullptr || lensOutputJ == nullptr
     || s->gasWallEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid pending wall-energy ledger range peek");
        return 1;
    }
    const size_t count = static_cast<size_t>(nFaces);
    if
    (
        copyToHost(s,
            gasWallEnergyJ,
            s->gasWallEnergy + firstFace,
            count,
            "cudaMemcpy compact gas-wall energy ledger peek"
        ) != 0
    )
    {
        return 1;
    }
    if (s->particleWallHeatTransferEnabled == 0)
    {
        std::fill_n(particleDepositedWallEnergyJ, count, 0.0);
        std::fill_n(particleReflectedWallEnergyJ, count, 0.0);
        std::fill_n(reboundOutputJ, count, 0.0);
        std::fill_n(lensOutputJ, count, 0.0);
        return 0;
    }
    if
    (
        s->particleWallDepositedEnergy == nullptr
     || s->particleWallReflectedEnergy == nullptr
     || downloadParticleLedger(s,
            particleDepositedWallEnergyJ,
            s->particleWallDepositedEnergy + firstFace,
            count,
            "cudaMemcpy compact deposited-particle wall energy peek"
        ) != 0
     || downloadParticleLedger(s,
            particleReflectedWallEnergyJ,
            s->particleWallReflectedEnergy + firstFace,
            count,
            "cudaMemcpy compact reflected-particle wall energy peek"
        ) != 0
     || peekContactOutput(s,firstFace,count,reboundOutputJ,lensOutputJ) != 0
    )
    {
        setLastErrorText(s, "invalid configured particle wall-energy ledgers");
        return 1;
    }
    return 0;
}

extern "C" int ugkwpGpuResidentStrictUploadWallEnergyLedgerRange
(
    void* handle,
    int firstFace,
    int nFaces,
    const double* gasWallEnergyJ,
    const double* particleDepositedWallEnergyJ,
    const double* particleReflectedWallEnergyJ,
    const double* reboundOutputJ,
    const double* lensOutputJ
)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        s == nullptr
     || s->deviceState == nullptr
     || gasWallEnergyJ == nullptr
     || particleDepositedWallEnergyJ == nullptr
     || particleReflectedWallEnergyJ == nullptr
     || reboundOutputJ == nullptr || lensOutputJ == nullptr
     || s->gasWallEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid pending wall-energy ledger range restore");
        return 1;
    }
    const size_t count = static_cast<size_t>(nFaces);
    if
    (
        copyToDevice(s,
            s->gasWallEnergy + firstFace,
            gasWallEnergyJ,
            count,
            "cudaMemcpy compact gas-wall energy ledger restore"
        ) != 0
    )
    {
        return 1;
    }
    if (s->particleWallHeatTransferEnabled == 0)
    {
        if
        (
            !std::all_of
            (
                particleDepositedWallEnergyJ,
                particleDepositedWallEnergyJ + count,
                [](const double value){ return value == 0.0; }
            )
         || !std::all_of
            (
                particleReflectedWallEnergyJ,
                particleReflectedWallEnergyJ + count,
                [](const double value){ return value == 0.0; }
            )
        )
        {
            if (ugkpPrepareParticleWallEnergyRestore(handle) != 0) return 1;
        }
        else return 0;
    }
    if
    (
        s->particleWallDepositedEnergy == nullptr
     || s->particleWallReflectedEnergy == nullptr
     || uploadParticleLedger(s,
            s->particleWallDepositedEnergy + firstFace,
            particleDepositedWallEnergyJ,
            count,
            "cudaMemcpy compact deposited-particle wall energy restore"
        ) != 0
     || uploadParticleLedger(s,
            s->particleWallReflectedEnergy + firstFace,
            particleReflectedWallEnergyJ,
            count,
            "cudaMemcpy compact reflected-particle wall energy restore"
        ) != 0
     || restoreContactOutput(s,firstFace,count,reboundOutputJ,lensOutputJ) != 0
    )
    {
        setLastErrorText(s, "invalid configured particle wall-energy ledgers");
        return 1;
    }
    return 0;
}



extern "C" int ugkwpGpuResidentStrictDownloadAndResetGasWallEnergy
(
    void* handle,
    int nFaces,
    double* gasWallEnergy
)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "gas-wall energy ledger download/reset") != 0
     || gasWallEnergy == nullptr
     || s->gasWallEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid gas-wall energy ledger download/reset input");
        return 1;
    }
    if
    (
        copyToHost(s,
            gasWallEnergy,
            s->gasWallEnergy,
            static_cast<size_t>(nFaces),
            "cudaMemcpy gas-wall energy ledger download"
        ) != 0
    )
    {
        return 1;
    }
    cudaError_t err = cudaMemsetAsync
    (
        s->gasWallEnergy,
        0,
        static_cast<size_t>(nFaces)*sizeof(GpuWallEnergy), nullptr
    );
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset gas-wall energy ledger reset", err);
        return 1;
    }
    return 0;
}

extern "C" int ugkwpGpuResidentStrictPeekParticleWallHeatLedgers
(
    void* handle,
    int nFaces,
    double* depositedWallEnergyJ,
    double* reflectedWallEnergyJ
)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "particle wall heat-ledger peek") != 0
     || depositedWallEnergyJ == nullptr
     || reflectedWallEnergyJ == nullptr
     || s->particleWallDepositedEnergy == nullptr
     || s->particleWallReflectedEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid particle wall heat-ledger peek");
        return 1;
    }
    if
    (
        downloadParticleLedger(s,
            depositedWallEnergyJ,
            s->particleWallDepositedEnergy,
            static_cast<size_t>(nFaces),
            "cudaMemcpy deposited-particle wall energy peek"
        ) != 0
     || downloadParticleLedger(s,
            reflectedWallEnergyJ,
            s->particleWallReflectedEnergy,
            static_cast<size_t>(nFaces),
            "cudaMemcpy reflected-particle wall energy peek"
        ) != 0
    )
    {
        return 1;
    }
    return 0;
}

extern "C" int ugkwpGpuResidentStrictDownloadAndResetParticleWallHeatLedgers
(
    void* handle,
    int nFaces,
    double* depositedWallEnergyJ,
    double* reflectedWallEnergyJ
)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "particle wall heat-ledger download/reset") != 0
     || depositedWallEnergyJ == nullptr
     || reflectedWallEnergyJ == nullptr
     || s->particleWallDepositedEnergy == nullptr
     || s->particleWallReflectedEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid particle wall heat-ledger download/reset");
        return 1;
    }
    if
    (
        downloadParticleLedger(s,
            depositedWallEnergyJ,
            s->particleWallDepositedEnergy,
            static_cast<size_t>(nFaces),
            "cudaMemcpy deposited-particle wall energy download"
        ) != 0
     || downloadParticleLedger(s,
            reflectedWallEnergyJ,
            s->particleWallReflectedEnergy,
            static_cast<size_t>(nFaces),
            "cudaMemcpy reflected-particle wall energy download"
        ) != 0
    )
    {
        return 1;
    }
    cudaError_t err = clearParticleLedger(s->particleWallDepositedEnergy,s->nFaces,nFaces,nullptr);
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset deposited-particle wall energy reset", err);
        return 1;
    }
    err = clearParticleLedger(s->particleWallReflectedEnergy,s->nFaces,nFaces,nullptr);
    if (err == cudaSuccess) err = clearContactOutput(s,nFaces,nullptr);
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset reflected-particle wall energy reset", err);
        return 1;
    }
    return 0;
}


extern "C" int ugkwpGpuResidentStrictResetGasWallEnergy(void* handle)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "gas-wall energy ledger reset") != 0
     || s->gasWallEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid gas-wall energy ledger reset input");
        return 1;
    }
    cudaError_t err = cudaMemsetAsync
    (
        s->gasWallEnergy,
        0,
        static_cast<size_t>(s->nFaces)*sizeof(GpuWallEnergy), nullptr
    );
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset gas-wall energy ledger reset", err);
        return 1;
    }
    return 0;
}

extern "C" int ugkwpGpuResidentStrictResetParticleWallHeatLedgers(void* handle)
{

    GpuWallEnergyState* s = asState(handle);
    if
    (
        validateState(s, "particle wall heat-ledger reset") != 0
     || s->particleWallDepositedEnergy == nullptr
     || s->particleWallReflectedEnergy == nullptr
    )
    {
        setLastErrorText(s, "invalid particle wall heat-ledger reset");
        return 1;
    }
    cudaError_t err = clearParticleLedger(s->particleWallDepositedEnergy,s->nFaces,s->nFaces,nullptr);
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset deposited-particle wall energy reset", err);
        return 1;
    }
    err = clearParticleLedger(s->particleWallReflectedEnergy,s->nFaces,s->nFaces,nullptr);
    if (err == cudaSuccess) err = clearContactOutput(s,s->nFaces,nullptr);
    if (err != cudaSuccess)
    {
        setLastError(s, "cudaMemset reflected-particle wall energy reset", err);
        return 1;
    }
    return 0;
}

#include "RadiationSettlement.H"

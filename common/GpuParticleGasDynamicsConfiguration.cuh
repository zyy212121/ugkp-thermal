#pragma once
#include "ParticleGasDynamicsApi.H"

inline int clearParticleEddySamples(DeviceState* s,size_t count)
{
    auto* cache=s->particleDynamics.eddySample;
    if (!cache || !count) return 0;
    const auto err=cudaMemset(cache,0,count*sizeof(*cache));
    if (err==cudaSuccess) return 0;
    setLastError("reset particle eddy samples",err);
    return 1;
}

__global__ void initialiseLegacyParticleEddyIdentity(unsigned long long* ids, int n)
{
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) ids[i] = (ids[i] & 0xffffff0000000000ULL) | static_cast<unsigned long long>(i);
}

extern "C" int ugkwpGpuResidentStrictParticleEddyHistory
(
    void* handle, int count, int sources, double* clocks, unsigned long long* serials,
    ugkp::exchange::EddyTransfer transfer
)
{
    auto* s=asState(handle);
    if (!s || !s->particleDynamics.eddyClock || count<0 || count>s->particleCapacity ||
        sources!=s->nBoundarySources || (sources && !s->particleDynamics.eddySerial))
    {
        setLastErrorText("invalid particle eddy history extent");
        return 1;
    }
    if (transfer!=ugkp::exchange::EddyTransfer::initialize && ((count && !clocks) || (sources && !serials)))
    {
        setLastErrorText("missing particle eddy history storage");
        return 1;
    }
    if ((transfer==ugkp::exchange::EddyTransfer::initialize || transfer==ugkp::exchange::EddyTransfer::restore)
        && clearParticleEddySamples(s,count)) return 1;
    if (transfer==ugkp::exchange::EddyTransfer::initialize)
    {
        if (!count) return 0;
        initialiseLegacyParticleEddyIdentity<<<(count+255)/256,256>>>(s->pOrigId,count);
        const auto err=cudaGetLastError();
        if (err!=cudaSuccess) { setLastError("initialise legacy eddy identities",err); return 1; }
        return 0;
    }
    if (transfer==ugkp::exchange::EddyTransfer::restore)
        return copyToDevice(s->particleDynamics.eddyClock,clocks,count,"restore particle eddy clocks")
            || copyToDevice(s->particleDynamics.eddySerial,serials,sources,"restore injection sequences");
    return copyToHost(clocks,s->particleDynamics.eddyClock,count,"download particle eddy clocks")
        || copyToHost(serials,s->particleDynamics.eddySerial,sources,"download injection sequences");
}

extern "C" int ugkwpGpuResidentStrictConfigureParticleGasDynamics
(
    void* handle, const ugkp::exchange::Dynamics* controls, int* source, int* eddySources
)
{
    auto* s=asState(handle);
    if (validateState(s,"configure particle gas dynamics") || !controls) return 1;
    if (controls->lift && !gasDragModelActive(s->dragModelId))
    {
        setLastErrorText("particleForces.lift saffmanMei requires an active dragModel");
        return 1;
    }
    auto& k=s->particleDynamics;
    k.mode=controls->wallProfile;
    k.drag=controls->wallDrag;
    k.dispersion=controls->dispersion;
    k.dispersionTimeScale=GpuReal(controls->dispersionTimeScale);
    k.lift=controls->lift;
    if (resolveParticleNearWallGasKernels(s)) return 1;
    if (source) *source=k.source;
    if (eddySources) *eddySources=k.dispersion && k.eddyClock ? s->nBoundarySources : -1;
    ++s->particleGraphEpoch;
    return copyToDevice(&s->deviceState->particleDynamics,&k,1,"configure particle gas dynamics");
}

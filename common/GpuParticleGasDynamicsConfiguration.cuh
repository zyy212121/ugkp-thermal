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

extern "C" int ugkwpGpuResidentStrictParticleSamplingHistory
(
    void* handle, int count, int sources, double* clocks, unsigned long long* serials,
    ugkp::exchange::SamplingTransfer transfer
)
{
    auto* s=asState(handle);
    if (!s || (count && !s->particleDynamics.eddyClock) || count<0 || count>s->particleCapacity ||
        sources!=s->nBoundarySources || (sources && !s->particleDynamics.injectionSerial))
    {
        setLastErrorText("invalid particle sampling history extent");
        return 1;
    }
    if (transfer!=ugkp::exchange::SamplingTransfer::initialize && ((count && !clocks) || (sources && !serials)))
    {
        setLastErrorText("missing particle sampling history storage");
        return 1;
    }
    if ((transfer==ugkp::exchange::SamplingTransfer::initialize || transfer==ugkp::exchange::SamplingTransfer::restore)
        && clearParticleEddySamples(s,count)) return 1;
    if (transfer==ugkp::exchange::SamplingTransfer::initialize)
    {
        if (!count) return 0;
        initialiseLegacyParticleEddyIdentity<<<(count+255)/256,256>>>(s->pOrigId,count);
        const auto err=cudaGetLastError();
        if (err!=cudaSuccess) { setLastError("initialise legacy eddy identities",err); return 1; }
        return 0;
    }
    if (transfer==ugkp::exchange::SamplingTransfer::restore)
        return (count && copyToDevice(s->particleDynamics.eddyClock,clocks,count,"restore particle eddy clocks"))
            || copyToDevice(s->particleDynamics.injectionSerial,serials,sources,"restore injection sequences");
    return (count && copyToHost(clocks,s->particleDynamics.eddyClock,count,"download particle eddy clocks"))
        || copyToHost(serials,s->particleDynamics.injectionSerial,sources,"download injection sequences");
}

extern "C" int ugkwpGpuResidentStrictConfigureParticleGasDynamics
(
    void* handle, const ugkp::exchange::Dynamics* controls, int* source, int* historySources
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
    if (historySources) *historySources=s->nBoundarySources || (k.dispersion && k.eddyClock) ? s->nBoundarySources : -1;
    ++s->particleGraphEpoch;
    return copyToDevice(&s->deviceState->particleDynamics,&k,1,"configure particle gas dynamics");
}

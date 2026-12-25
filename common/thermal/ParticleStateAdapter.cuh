#pragma once
#include "../gpu/WorkPlan.H"
#include "../ParticleSplitDirectory.cuh"
#include "../gpu/FrozenReadback.cuh"
#include "ParticleStateApi.H"
namespace {
using ParticleSnapshot=ugkp::thermal::ParticleState<>;
__global__ void uploadParticleSnapshotKernel(DeviceState* sp,int begin,int count,const ParticleSnapshot* in) {
    DeviceState& s=*sp;
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.x) {
        const int i=begin+k;const ParticleSnapshot& q=in[k];
        s.particleDynamics.invalidateEddySample(i);
#define UGKP_PARTICLE_FIELD(Field,Value) s.Field[i]=q.Value;
#define UGKP_PARTICLE_OPTIONAL(Field,Value) if(s.Field)s.Field[Foam::gpuWall::coldWallFieldSlot(s,s.Field,i)]=q.Value;
#define UGKP_PARTICLE_ARRAY(Field,Value,N) if(s.Field)for(int j=0;j<N;++j)s.Field[Foam::gpuWall::coldWallFieldSlot(s,s.Field,i)*N+j]=q.Value[j];
#include "ParticleStateFields.inc"
#undef UGKP_PARTICLE_FIELD
#undef UGKP_PARTICLE_OPTIONAL
#undef UGKP_PARTICLE_ARRAY
    }
}
__global__ void downloadParticleSnapshotKernel(DeviceState* sp,int begin,int count,ParticleSnapshot* out) {
    const DeviceState& s=*sp;
    for(int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.x) {
        const int i=begin+k;ParticleSnapshot q{};
#define UGKP_PARTICLE_FIELD(Field,Value) q.Value=s.Field[i];
#define UGKP_PARTICLE_OPTIONAL(Field,Value) if(s.Field){const int slot=Foam::gpuWall::coldWallFieldSlot(s,s.Field,i);q.Value=slot>=0?s.Field[slot]:0;}
#define UGKP_PARTICLE_ARRAY(Field,Value,N) if(s.Field)for(int j=0;j<N;++j){const int slot=Foam::gpuWall::coldWallFieldSlot(s,s.Field,i);q.Value[j]=slot>=0?s.Field[slot*N+j]:0;}
#include "ParticleStateFields.inc"
#undef UGKP_PARTICLE_FIELD
#undef UGKP_PARTICLE_OPTIONAL
#undef UGKP_PARTICLE_ARRAY
        q.thermal.initialized=true;
        q.energy=q.thermal.status?q.mass*(particleEffectiveSpecificEnthalpyDevice(s,i)+q.thermal.coldEnthalpyDatum):0;


        if(q.state && q.face>=0 && q.face<s.nFaces) {
            q.contactRelativeVelocity={q.thermal.savedVelocity[0]-ugkwp::particleWallVelocityX(s,q.face),
                q.thermal.savedVelocity[1]-ugkwp::particleWallVelocityY(s,q.face),
                q.thermal.savedVelocity[2]-ugkwp::particleWallVelocityZ(s,q.face)};

        }
        ugkp::thermal::normalizeParticleContactMechanicalEnergy(q);
        out[k]=q;
    }
}
struct ParticleSnapshotBuffer {
    ParticleSnapshot* device=nullptr;
    ~ParticleSnapshotBuffer(){if(device)cudaFree(device);}
};
constexpr int particleSnapshotChunk=65536;
}
namespace ugkp { namespace thermal {
ParticleSnapshotShape particleSnapshotShape(void* owner,void* rawStream) {
    DeviceState* s=asState(owner);
    if (validateState(s,"accepted particle snapshot shape")) gpu::snapshotDataFailure(lastError);
    const auto stream=static_cast<cudaStream_t>(rawStream);
    int count=0;
    if(!s->particleCountDevice)gpu::snapshotDataFailure("missing accepted particle count");
    gpu::checkSnapshotCopy(cudaMemcpyAsync(&count,s->particleCountDevice,sizeof(count),cudaMemcpyDeviceToHost,stream),
        "download accepted particle count");
    gpu::checkSnapshotCopy(cudaStreamSynchronize(stream),"collect accepted particle count");
    if(count<0 || count>s->particleCapacity || s->nBoundarySources<0)
        gpu::snapshotDataFailure("invalid accepted particle or source count");
    const auto& k=s->particleDynamics;
    return {count,s->nBoundarySources,s->sourceFace,s->sourceResidualMass,
        k.dispersion?k.eddyClock:nullptr,k.injectionSerial};
}
void packParticleSnapshot(void* owner,int count,ParticleState<>* output,void* rawStream) {
    DeviceState* s=asState(owner);
    if(validateState(s,"freeze accepted particle snapshot"))gpu::snapshotDataFailure(lastError);
    if(count<0 || count>s->particleCapacity || (count && !output))
        gpu::snapshotDataFailure("missing accepted particle snapshot storage");
    if(!count)return;
    const auto width=ugkp::gpu::workPlan().particleBlockThreads;
    downloadParticleSnapshotKernel<<<(count+width-1)/width,width,0,static_cast<cudaStream_t>(rawStream)>>>(
        s->deviceState,0,count,output);
    gpu::checkSnapshotCopy(cudaGetLastError(),"freeze accepted particle history");
}
int uploadParticleState(void* owner,int count,const ParticleState<>* particles,
    const ugkp::exchange::ParticleSamplingHistory& eddies) {
    DeviceState* s=asState(owner);
    if(validateState(s,"complete particle state upload"))return 1;
    if(count<0 || count>s->particleCapacity || (count && !particles)) {
        setLastErrorText("invalid complete particle state upload count/storage");return 1;
    }
    for(int i=0;i<count;++i) {
        const auto& p=particles[i];
        if(!p.thermal.initialized || p.state<0 || p.state>3 ||
           static_cast<unsigned char>(p.thermal.status)!=p.thermal.status ||
           (p.thermal.status && (p.cell<0 || p.cell>=s->nCells)) ||
           (p.state && (p.face<0 || p.face>=s->nFaces))) {
            setLastErrorText("complete particle state requires initialized history and valid mesh association");return 1;
        }
        if(p.state && !s->particleStuckModelConfigured) {
            setLastErrorText("attached particle state requires configured shared contact model");return 1;
        }
#define UGKP_PARTICLE_FIELD(Field,Value)
#define UGKP_PARTICLE_OPTIONAL(Field,Value) if(!s->Field && p.Value!=0) {setLastErrorText("missing resident storage for " #Field);return 1;}
#define UGKP_PARTICLE_ARRAY(Field,Value,N) if(!s->Field)for(int j=0;j<N;++j)if(p.Value[j]!=0) {setLastErrorText("missing resident storage for " #Field);return 1;}
#include "ParticleStateFields.inc"
#undef UGKP_PARTICLE_FIELD
#undef UGKP_PARTICLE_OPTIONAL
#undef UGKP_PARTICLE_ARRAY
    }
    ParticleSnapshotBuffer buffer;
    if(count && allocate(buffer.device,std::min(count,particleSnapshotChunk),"particle state staging"))return 1;
    if(s->pColdHandle) {
        Foam::gpuWall::ColdWall1DHandles pool{s->pColdHandle,s->compactPColdHandle,
            s->coldFreeHandles,s->coldFreeCounts,s->particleCapacity};
        Foam::gpuWall::initialiseColdWall1DHandlesKernel<<<(s->particleCapacity+coldWallBlockThreads-1)/coldWallBlockThreads,coldWallBlockThreads>>>(pool,count);
    }
    const auto& k=s->particleDynamics;
    if(k.dispersion || s->nBoundarySources) {
        if(!eddies.matches(k.dispersion ? count : 0,s->nBoundarySources)){
            setLastErrorText("particle sampling history does not match the particle and source counts");return 1;
        }
        auto e=cudaSuccess;
        if(!eddies.clocks.empty())e=cudaMemcpyAsync(k.eddyClock,eddies.clocks.data(),count*sizeof(double),cudaMemcpyHostToDevice);
        if(e==cudaSuccess && s->nBoundarySources)e=cudaMemcpyAsync(k.injectionSerial,eddies.serials.data(),
            eddies.serials.size()*sizeof(*k.injectionSerial),cudaMemcpyHostToDevice);
        if(e!=cudaSuccess){setLastError("restore particle sampling history",e);return 1;}
    }
    if(syncDeviceState(s,"particle state upload view"))return 1;
    cudaError_t err=cudaMemset(s->pStatus,0,size_t(s->particleCapacity)*sizeof(*s->pStatus));
    if(err!=cudaSuccess){setLastError("particle state status reset",err);return 1;}
    for(int begin=0;begin<count;) {
        const int n=std::min(count-begin,particleSnapshotChunk);
        if(copyToDevice(buffer.device,particles+begin,n,"particle state upload chunk"))return 1;
        uploadParticleSnapshotKernel<<<(n+ugkp::gpu::workPlan().particleBlockThreads-1)/ugkp::gpu::workPlan().particleBlockThreads,ugkp::gpu::workPlan().particleBlockThreads>>>(s->deviceState,begin,n,buffer.device);
        err=cudaGetLastError();if(err!=cudaSuccess){setLastError("particle state unpack",err);return 1;}
        begin+=n;
    }
    if(publishRestartParticleCount(s,count))return 1;
    s->preBaseDirectoryReady=0;resetParticleSplitDirectory(*s);
    err=cudaMemset(s->wallBoundParticleCountDevice,0,sizeof(int));
    if(err!=cudaSuccess){setLastError("particle wall directory reset",err);return 1;}
    if(count)rebuildWallBoundParticleDirectoryKernel<<<s->particleWorkGrid,s->particleBlockThreads>>>(s->deviceState);
    err=cudaGetLastError();if(err!=cudaSuccess){setLastError("particle wall directory rebuild",err);return 1;}
    const int code=rebuildResidentParticleMomentsFromParticles(s,count);
    if(!code)s->particleGeometryDirty=false;
    return code;
}
int downloadParticleState(void* owner,std::vector<ParticleState<>>& particles,
    ugkp::exchange::ParticleSamplingHistory& eddies) {
    DeviceState* s=asState(owner);
    if(validateState(s,"complete particle state download"))return 1;
    int count=0;if(copyToHost(&count,s->particleCountDevice,1,"particle state download count"))return 1;
    if(count<0 || count>s->particleCapacity){setLastErrorText("invalid resident particle count");return 1;}
    std::vector<ParticleState<>> candidate(count);
    const auto& k=s->particleDynamics;
    if(k.dispersion || s->nBoundarySources) {
        eddies.clocks.resize(k.dispersion ? count : 0);
        eddies.serials.resize(s->nBoundarySources);
        if(!eddies.clocks.empty()) {
            auto e=cudaMemcpyAsync(eddies.clocks.data(),k.eddyClock,count*sizeof(double),cudaMemcpyDeviceToHost);
            if(e==cudaSuccess && s->nBoundarySources)e=cudaMemcpyAsync(eddies.serials.data(),k.injectionSerial,
                eddies.serials.size()*sizeof(*k.injectionSerial),cudaMemcpyDeviceToHost);
            if(e!=cudaSuccess){setLastError("download particle sampling history",e);return 1;}
        } else if(copyToHost(eddies.serials.data(),k.injectionSerial,eddies.serials.size(),"download injection sequences"))return 1;
    }
    ParticleSnapshotBuffer buffer;
    if(count && allocate(buffer.device,std::min(count,particleSnapshotChunk),"particle state staging"))return 1;
    for(int begin=0;begin<count;) {
        const int n=std::min(count-begin,particleSnapshotChunk);
        downloadParticleSnapshotKernel<<<(n+ugkp::gpu::workPlan().particleBlockThreads-1)/ugkp::gpu::workPlan().particleBlockThreads,ugkp::gpu::workPlan().particleBlockThreads>>>(s->deviceState,begin,n,buffer.device);
        const auto err=cudaGetLastError();if(err!=cudaSuccess){setLastError("particle state pack",err);return 1;}
        if(copyToHost(candidate.data()+begin,buffer.device,n,"particle state download chunk"))return 1;
        begin+=n;
    }
    const int rc=s->diagnosticOwner->completeReadback(0,count!=0);
    if(rc==0)particles.swap(candidate);
    return rc;
}
}}

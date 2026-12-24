#pragma once
#include "ParticleGeometryApi.H"
#include "../ParticleSplitDirectory.cuh"
namespace {
__global__ void invalidateParticleGeometryDirectory(DeviceState* sp,bool planesChanged=false){
    if(threadIdx.x||blockIdx.x)return;
    if(planesChanged) sp->reception.donorBounds=nullptr;
    sp->preBaseDirectoryReady=0;resetParticleSplitDirectory(*sp);
}


#include "GpuParticleRelocation.cuh"

int refreshParticleGeometryMoments(DeviceState* s){
    relocateMobileParticleCellsKernel<<<s->particleWorkGrid,s->particleBlockThreads>>>(s->deviceState);
    const auto error=cudaGetLastError();if(error!=cudaSuccess){setLastError("relocate particles on refreshed mesh",error);return 1;}


    const int code=rebuildResidentParticleMomentsFromParticles(s,s->particleCapacity,false);
    if(!code)s->particleGeometryDirty=false;
    return code;
}
template<class Scalar> __device__ inline GpuGeometry trackingMetric(
    const Scalar* field,const GpuGeometry* tracking,int face) {
    if constexpr(std::is_same_v<Scalar,GpuGeometry>)return field[face];
    return tracking[face];
}
__global__ void refreshParticleTrackingGeometryKernel(DeviceState* sp,
    ugkp::thermal::ParticleTrackingBoundaryView boundary) {
    DeviceState& s=*sp;
    if(!ugkp::diagnostics::blockMayProceed(s.diagnostics))return;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=s.nCells)return;
    const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    for(int p=begin;p<end;++p) {
        const int f=s.cellFaceId[p];
        const auto plane=ugkp::thermal::particleTrackingPlane(c,s.faceOwner[f],
            trackingMetric(s.Sfx,s.trackingSfx,f),trackingMetric(s.Sfy,s.trackingSfy,f),
            trackingMetric(s.Sfz,s.trackingSfz,f),trackingMetric(s.magSf,s.trackingMagSf,f),
            s.faceCx[f],s.faceCy[f],s.faceCz[f],GpuGeometry(OfSmall));
        s.planeNx[p]=plane.x;s.planeNy[p]=plane.y;s.planeNz[p]=plane.z;s.planeD[p]=plane.d;
        const bool internal=f<s.nInternalFaces;
        const int kind=internal?0:boundary.kind[f];
        s.cellFaceKind[p]=kind;
        s.cellFaceNeighbor[p]=internal?(s.faceOwner[f]==c?s.faceNeighbour[f]:s.faceOwner[f])
            :(kind==ugkp::particleTracking::ThermalFaceKinds::periodic?s.faceNeighbour[f]:-1);
        s.cellFaceRestitution[p]=internal?1.:boundary.restitution[f];
        s.cellFaceTangential[p]=internal?1.:boundary.tangential[f];
    }
}
__global__ void mapAttachedParticleGeometryKernel(DeviceState* sp,
    ugkp::thermal::ParticleSurfaceGeometry previous,ugkp::thermal::ParticleSurfaceGeometry endpoint,
    const int* faceMap) {
    DeviceState& s=*sp;
    if(!ugkp::diagnostics::blockMayProceed(s.diagnostics))return;
    const int count=*s.particleCountDevice;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
        if(s.pStatus[i]==0||s.pStuck[i]==Foam::gpuThermal::particleWallMobile)continue;
        const int oldFace=s.pStuckFaceId[i];
        const int newFace=oldFace>=0&&oldFace<previous.nFaces?(faceMap?faceMap[oldFace]:oldFace):-1;
        const auto mapped=ugkp::thermal::mapAttachedParticleGeometry(previous,endpoint,oldFace,newFace,
            {s.px[i],s.py[i],s.pz[i]});
        if(!mapped.valid||mapped.cell>=s.nCells||mapped.face<s.nInternalFaces) {
            using namespace ugkp::diagnostics;
            auto record=makeRecord(Code::InvalidPhysicalState,30710,0,0,EntityKind::Particle,i,-1,oldFace,newFace);
            recordFatal(s.diagnostics,record);continue;
        }
        s.px[i]=mapped.position.x;s.py[i]=mapped.position.y;s.pz[i]=mapped.position.z;


        s.pCellId[i]=mapped.cell;s.pStuckFaceId[i]=mapped.face;
    }
}
}
namespace ugkp { namespace thermal {
int refreshParticleTrackingGeometry(void* owner,const ParticleTrackingBoundaryView& boundary,cudaStream_t stream) {
    auto* s=asState(owner);
    if(validateState(s,"refresh resident particle tracking geometry"))return 1;
    if constexpr(!std::is_same_v<GpuReal,GpuGeometry>){
        if(s->nFaces&&(!s->trackingSfx||!s->trackingSfy||!s->trackingSfz||!s->trackingMagSf)){
            setLastErrorText("particle face geometry is unavailable");return 1;
        }
    }
    if(boundary.nFaces!=s->nFaces || (s->nFaces>s->nInternalFaces
       && (!boundary.kind||!boundary.restitution||!boundary.tangential))) {
        setLastErrorText("particle tracking requires matching resident boundary topology/coefficients");return 1;
    }
    if(s->nBoundarySources&&s->boundaryInjection.offsets&&(boundary.nPoints||boundary.points)){
        if(!boundary.points||boundary.nPoints!=s->boundaryInjection.pointCount){
            setLastErrorText("moving injection requires the original point topology");return 1;
        }
        const int threads=s->fixedFaceBlockThreads;
        buildBoundaryInjectionKernel<true><<<(s->nBoundarySources+threads-1)/threads,threads,0,stream>>>(
            s->deviceState,boundary.points);
        const auto error=cudaGetLastError();
        if(error!=cudaSuccess){setLastError("refresh moving injection polygons",error);return 1;}
    }
    if(s->nCells) {
        refreshParticleTrackingGeometryKernel<<<(s->nCells+s->fixedCellBlockThreads-1)/s->fixedCellBlockThreads,s->fixedCellBlockThreads,0,stream>>>(s->deviceState,boundary);
        const auto error=cudaGetLastError();
        if(error!=cudaSuccess){setLastError("refresh resident particle tracking geometry",error);return 1;}
    }
    invalidateParticleGeometryDirectory<<<1,1,0,stream>>>(s->deviceState,true);
    const auto invalidated=cudaGetLastError();
    if(invalidated!=cudaSuccess){setLastError("invalidate moved particle directory",invalidated);return 1;}
    s->reception.donorBounds=nullptr;
    s->preBaseDirectoryReady=0;resetParticleSplitDirectory(*s);s->particleGeometryDirty=true;
    return 0;
}
int relocateMobileParticles(void* owner,cudaStream_t stream) {
    auto* s=asState(owner);
    if(validateState(s,"relocate mobile particles after mesh correction"))return 1;
    if(s->particleCapacity>0){
        relocateMobileParticleCellsKernel<<<s->particleWorkGrid,s->particleBlockThreads,0,stream>>>(s->deviceState);
        const auto error=cudaGetLastError();
        if(error!=cudaSuccess){setLastError("relocate mobile particles after mesh correction",error);return 1;}
    }
    invalidateParticleGeometryDirectory<<<1,1,0,stream>>>(s->deviceState);
    const auto invalidated=cudaGetLastError();
    if(invalidated!=cudaSuccess){setLastError("invalidate moved particle directory",invalidated);return 1;}
    s->preBaseDirectoryReady=0;resetParticleSplitDirectory(*s);s->particleGeometryDirty=true;
    return 0;
}
int mapAttachedParticles(void* owner,const ParticleSurfaceGeometry& previous,
    const ParticleSurfaceGeometry& endpoint,const int* faceMap,cudaStream_t stream) {
    auto* s=asState(owner);
    if(validateState(s,"map attached particle geometry"))return 1;
    if(endpoint.nFaces!=s->nFaces||previous.nFaces!=s->nFaces
       ||previous.nPoints<=0||endpoint.nPoints!=previous.nPoints
       ||!previous.faceOffsets||!previous.facePoints||!previous.points
       ||!endpoint.faceOffsets||!endpoint.facePoints||!endpoint.points||!endpoint.owner) {
        setLastErrorText("attached particle mapping requires matching, resident topology-preserving geometry");return 1;
    }
    if(s->particleCapacity>0) {
        mapAttachedParticleGeometryKernel<<<s->particleWorkGrid,s->particleBlockThreads,0,stream>>>
            (s->deviceState,previous,endpoint,faceMap);
        const auto error=cudaGetLastError();if(error!=cudaSuccess){setLastError("map attached particle geometry",error);return 1;}
    }
    invalidateParticleGeometryDirectory<<<1,1,0,stream>>>(s->deviceState);
    const auto invalidated=cudaGetLastError();
    if(invalidated!=cudaSuccess){setLastError("invalidate moved particle directory",invalidated);return 1;}
    s->preBaseDirectoryReady=0;resetParticleSplitDirectory(*s);s->particleGeometryDirty=true;
    return 0;
}
gpu::ExecutionGraphNode appendParticleGeometryMoments(void* owner,gpu::ExecutionGraph graph,
    gpu::ExecutionGraphNode dependency,cudaStream_t stream){
    auto* state=asState(owner);
    if(validateState(state,"append particle geometry moment recovery"))throw std::runtime_error(lastError);
    using namespace gpu::executionGraphDetail;
    const DeviceState saved=*state;
    try{
        state->particleCaptureStream=stream;state->particleCaptureRoot=graph;
        state->preBaseDirectoryReady=0;resetParticleSplitDirectory(*state);
        const auto node=appendRecorded(graph,dependency?std::vector<cudaGraphNode_t>{dependency}:std::vector<cudaGraphNode_t>{},stream,[&]{
            invalidateParticleGeometryDirectory<<<1,1,0,stream>>>(state->deviceState);
            if(state->particleCapacity>0)relocateMobileParticleCellsKernel<<<state->particleWorkGrid,state->particleBlockThreads,0,stream>>>(state->deviceState);
            checked(cudaGetLastError());
            if(state->nCells&&rebuildResidentParticleMomentsFromParticles(state,state->particleCapacity,false))
                throw std::runtime_error(lastError);
        });
        *state=saved;return node;
    }catch(...){*state=saved;throw;}
}
int refreshAcceptedParticleGeometryMoments(void* owner,cudaStream_t gasStream){
    auto* s=asState(owner);
    if(orderParticlePhaseAfterGas(owner,gasStream))return 1;
    const int code=s->particleGeometryDirty?refreshParticleGeometryMoments(s):0;
    if(orderGasAfterParticlePhase(owner,gasStream))return 1;
    return code;
}
}}

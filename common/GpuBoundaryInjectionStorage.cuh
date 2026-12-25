#pragma once
#include "ParticleSamplingHistory.H"

void releaseBoundaryInjection(ugkwp::BoundaryInjectionStorage& g) {
    release(g.offsets); release(g.vertices); release(g.scratch);
    release(g.counts); release(g.triangles);
}

void releaseBoundarySources(DeviceState* s) {
    releaseBoundaryInjection(s->boundaryInjection);
    release(s->sourceCell);
    release(s->sourceFace);
    release(s->sourcePx);
    release(s->sourcePy);
    release(s->sourcePz);
    release(s->sourceUx);
    release(s->sourceUy);
    release(s->sourceUz);
    release(s->sourceT);
    release(s->sourceTheta);
    release(s->sourceThetaFunction);
#if GPU_OPERATOR_THERMAL
    release(s->diameterTable);
    s->diameterRows=0;
#elif defined(UGKP_DEVELOPMENT_PROBES)
    release(s->sourceInjectedCount);
#endif
    release(s->sourceMassRate);
    release(s->sourceResidualMass);
    release(s->particleDynamics.injectionSerial);
    s->nBoundarySources=0;
}

bool validBoundarySourceAddressing(const DeviceState& s,int n,const int* cells,const int* faces){
    if(n>ugkp::exchange::injectionSourceLimit){setLastErrorText("too many inlet faces for particle source identities");return false;}
    if(n<0||(n&&(!cells||!faces))){setLastErrorText("invalid boundary source addresses");return false;}
    for(int j=0;j<n;++j)if(cells[j]<0||cells[j]>=s.nCells||faces[j]<0||faces[j]>=s.nFaces){
        setLastErrorText("boundary source outside the mesh");return false;
    }
    return true;
}

template<bool moving>
__global__ void buildBoundaryInjectionKernel(DeviceState* sp,const ugkp::gpu::geometry::Point* points) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<sp->nBoundarySources)ugkwp::rebuildBoundaryInjectionSource<moving>(*sp,j,points);
}

extern "C" int ugkwpGpuResidentStrictUploadBoundarySourceGeometry
(void* handle,int nVertices,const int* offsets,const int* vertices,
 int nPoints,const ugkp::gpu::geometry::Point* points) {
    DeviceState* s=asState(handle);
    if(validateState(s,"boundary injection polygon upload"))return 1;
    if(nVertices<0||nPoints<0){setLastErrorText("negative injection polygon size");return 1;}
    ugkwp::BoundaryInjectionStorage g;
    ugkp::gpu::geometry::Point* initial=nullptr;
    int rc=0;
    if(nVertices>0&&s->nBoundarySources>0) {
        if(nPoints<=0||!points||!offsets||!vertices||offsets[0]!=0||offsets[s->nBoundarySources]!=nVertices){
            setLastErrorText("invalid injection polygon extents");return 1;
        }
        for(int j=0;j<s->nBoundarySources;++j)if(offsets[j+1]<offsets[j]){
            setLastErrorText("unordered injection polygon offsets");return 1;
        }
        for(int v=0;v<nVertices;++v)if(vertices[v]<0||vertices[v]>=nPoints){
            setLastErrorText("injection vertex outside mesh");return 1;
        }
        g.pointCount=nPoints;
        rc|=allocate(g.offsets,size_t(s->nBoundarySources+1),"allocate injection polygon offsets");
        rc|=allocate(g.vertices,size_t(nVertices),"allocate injection polygon vertices");
        rc|=allocate(g.scratch,size_t(nVertices),"allocate injection polygon scratch");
        rc|=allocate(g.counts,size_t(s->nBoundarySources),"allocate injection triangle counts");
        rc|=allocate(initial,size_t(nPoints),"allocate injection polygon points");
        rc|=allocate(g.triangles,size_t(nVertices),"allocate injection triangles");
        if(rc){releaseBoundaryInjection(g);release(initial);return rc;}
        rc|=copyToDevice(g.offsets,offsets,size_t(s->nBoundarySources+1),"copy injection polygon offsets");
        rc|=copyToDevice(g.vertices,vertices,size_t(nVertices),"copy injection polygon vertices");
        rc|=copyToDevice(initial,points,size_t(nPoints),"copy injection polygon points");
    }
    if(rc){releaseBoundaryInjection(g);release(initial);return rc;}
    auto previous=s->boundaryInjection;
    s->boundaryInjection=g;
    rc=syncDeviceState(s,"publish boundary injection storage");
    if(rc){s->boundaryInjection=previous;releaseBoundaryInjection(g);release(initial);return rc;}
    releaseBoundaryInjection(previous);
    if(!g.offsets)return 0;
    buildBoundaryInjectionKernel<false><<<(s->nBoundarySources+s->fixedFaceBlockThreads-1)/s->fixedFaceBlockThreads,s->fixedFaceBlockThreads>>>(s->deviceState,initial);
    auto err=cudaGetLastError();
    if(err==cudaSuccess)err=cudaStreamSynchronize(nullptr);
    release(initial);
    if(err!=cudaSuccess){setLastError("build initial injection polygons",err);return 1;}
    return 0;
}

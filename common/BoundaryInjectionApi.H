#pragma once
#include "BoundaryInjectionSampling.H"
#include "gpu/PolyhedralGeometryMath.H"
namespace ugkwp {
struct BoundaryInjectionStorage {
    int* offsets=nullptr;
    int* vertices=nullptr;
    int* scratch=nullptr;
    int* counts=nullptr;
    int pointCount=0;
    BoundaryInjectionTriangle* triangles=nullptr;
};

template<bool moving,class State>
#ifdef __CUDACC__
__host__ __device__
#endif
inline void rebuildBoundaryInjectionSource(State& s,int j,const ugkp::gpu::geometry::Point* points) {
    using ugkp::gpu::geometry::Point;
    auto& g=s.boundaryInjection;
    const int f=s.sourceFace[j];
    const Point centre{s.faceCx[f],s.faceCy[f],s.faceCz[f]};
    if constexpr(moving) {
        const int c=s.sourceCell[j];
        const Point p=injectionAnchor(centre,{s.Cx[c],s.Cy[c],s.Cz[c]});
        s.sourcePx[j]=p.x;s.sourcePy[j]=p.y;s.sourcePz[j]=p.z;
    }
    const Point anchor{s.sourcePx[j],s.sourcePy[j],s.sourcePz[j]};
    const int begin=g.offsets[j],count=g.offsets[j+1]-begin;
    g.counts[j]=buildBoundaryInjectionTriangles(points,g.vertices+begin,count,
        g.scratch+begin,g.triangles+begin,centre,{s.Sfx[f],s.Sfy[f],s.Sfz[f]},anchor-centre);
}
}

extern "C" int ugkwpGpuResidentStrictUploadBoundarySourceGeometry
(void* handle, int nVertices, const int* offsets, const int* vertices,
 int nPoints, const ugkp::gpu::geometry::Point* points);

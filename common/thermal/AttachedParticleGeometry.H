#pragma once
#include "../gpu/PolyhedralGeometryMath.H"
#if defined(__CUDACC__)
#define UGKP_ATTACHED_HD __host__ __device__
#else
#define UGKP_ATTACHED_HD
#endif
namespace ugkp { namespace thermal {
using ParticleGeometryPoint=gpu::geometry::Point;



struct ParticleSurfaceGeometry {
    int nFaces=0,nPoints=0;
    const int* faceOffsets=nullptr;
    const int* facePoints=nullptr;
    const int* owner=nullptr;
    const ParticleGeometryPoint* points=nullptr;
};
struct AttachedGeometryResult {
    ParticleGeometryPoint position{};
    int face=-1,cell=-1;bool valid=false;
};
namespace attachedGeometry {
using namespace gpu::geometry;
struct Coordinates {double b=0,c=0;Point closest{};bool valid=false;};


UGKP_ATTACHED_HD inline Coordinates closestTriangle(Point p,Point a,Point b,Point c) {
    const Point ab=b-a,ac=c-a,ap=p-a;
    const double area2=dot(cross(ab,ac),cross(ab,ac));
    if(!(area2>0)||!std::isfinite(area2))return {};
    const auto weights=closestTriangleWeights(dot(ab,ap),dot(ac,ap),dot(ab,p-b),dot(ac,p-b),dot(ab,p-c),dot(ac,p-c));
    const double v=weights.b,w=weights.c;
    const Point q=a+ab*v+ac*w;
    return {v,w,q,std::isfinite(v)&&std::isfinite(w)&&finite(q)};
}

}
UGKP_ATTACHED_HD inline AttachedGeometryResult mapAttachedParticleGeometry(
    const ParticleSurfaceGeometry& old,const ParticleSurfaceGeometry& next,
    int oldFace,int newFace,ParticleGeometryPoint position) {
    using namespace gpu::geometry;using namespace attachedGeometry;
    AttachedGeometryResult out;
    if(oldFace<0||oldFace>=old.nFaces||newFace<0||newFace>=next.nFaces
       ||!old.faceOffsets||!old.facePoints||!old.points
       ||!next.faceOffsets||!next.facePoints||!next.points||!next.owner)return out;
    const int begin=old.faceOffsets[oldFace],end=old.faceOffsets[oldFace+1];
    const int nb=next.faceOffsets[newFace],ne=next.faceOffsets[newFace+1];
    if(end-begin<3||end-begin!=ne-nb)return out;
    for(int j=nb;j<ne;++j)if(next.facePoints[j]<0||next.facePoints[j]>=next.nPoints)return out;
    for(int k=begin;k<end;++k) {
        if(old.facePoints[k]<0||old.facePoints[k]>=old.nPoints||old.facePoints[k]>=next.nPoints)return out;
        bool found=false;for(int j=nb;j<ne;++j)found=found||old.facePoints[k]==next.facePoints[j];
        if(!found)return out;
    }
    TopologyView a{};a.faceOffsets=old.faceOffsets;a.facePoints=old.facePoints;
    TopologyView b{};b.faceOffsets=next.faceOffsets;b.facePoints=next.facePoints;
    const auto oldGeometry=faceGeometry(oldFace,a,old.points),newGeometry=faceGeometry(newFace,b,next.points);
    if(oldGeometry.invalid||newGeometry.invalid)return out;
    const Point oldN=normalized(oldGeometry.area),newN=normalized(newGeometry.area);
    const int ia=old.facePoints[begin];int ib=-1,ic=-1;Coordinates selected;
    double distance=std::numeric_limits<double>::max();
    for(int k=begin+1;k+1<end;++k) {
        const int kb=old.facePoints[k],kc=old.facePoints[k+1];
        const auto candidate=closestTriangle(position,old.points[ia],old.points[kb],old.points[kc]);
        const double d=dot(position-candidate.closest,position-candidate.closest);
        if(candidate.valid&&std::isfinite(d)&&d<distance){distance=d;selected=candidate;ib=kb;ic=kc;}
    }
    if(ib<0)return out;
    const double offset=dot(position-selected.closest,oldN);
    out.position=next.points[ia]+(next.points[ib]-next.points[ia])*selected.b
        +(next.points[ic]-next.points[ia])*selected.c+newN*offset;
    out.face=newFace;out.cell=next.owner[newFace];
    out.valid=finite(out.position)&&out.cell>=0;
    return out;
}
}}
#undef UGKP_ATTACHED_HD

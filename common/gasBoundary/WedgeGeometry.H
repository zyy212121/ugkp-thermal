#pragma once

#include "../GpuPrecisionTypes.H"
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define UGKP_WEDGE_HD __host__ __device__
#else
#define UGKP_WEDGE_HD
#endif

namespace ugkp { namespace boundary {

// One record per nonempty wedge patch. Face numbers use mesh addressing.
// An ordinary slip/symmetry patch has no records and uses its planar rule.
struct WedgePatch {
    int begin=0, count=0;
    GpuReal axis[3]{}, centreNormal[3]{}, faceTransform[9]{};

    UGKP_WEDGE_HD bool contains(int f) const {
        return f>=begin && f-begin<count;
    }
    template<class R> UGKP_WEDGE_HD void rotate(R& x,R& y,R& z) const {
        const R a=x,b=y,c=z;
        x=R(faceTransform[0])*a+R(faceTransform[1])*b+R(faceTransform[2])*c;
        y=R(faceTransform[3])*a+R(faceTransform[4])*b+R(faceTransform[5])*c;
        z=R(faceTransform[6])*a+R(faceTransform[7])*b+R(faceTransform[8])*c;
    }

    // Half the sum of an impulse and its reflection in the meridional
    // plane. Apply once to the accumulated gas impulse. Particle velocities,
    // fluctuation energy and the energy ledger retain all three components.
    template<class R> UGKP_WEDGE_HD void mirrorMean(R& x,R& y,R& z) const {
        const R q=x*centreNormal[0]+y*centreNormal[1]+z*centreNormal[2];
        x-=q*centreNormal[0];y-=q*centreNormal[1];z-=q*centreNormal[2];
    }
};

// OpenFOAM forms faceT from the arithmetic mean of unit face normals.
// For double-precision mesh input its reduction can lose gamma_(n-1).
// R*R^T and det(R) involve a squared norm. Keep the original tensor and
// the tighter bounds for the separately normalised axis and centre plane.
inline double wedgeRotationError(const WedgePatch& w) {
    const double u=0.5*std::numeric_limits<double>::epsilon();
    const double nu=(w.count>1 ? w.count-1 : 0)*u;
    const double gamma=nu/(1.-nu);
    return 128*double(GPU_REAL_EPSILON)+gamma*(2.+gamma);
}

inline void validateWedge(const WedgePatch& w) {
    const double rotationError=wedgeRotationError(w);
    const auto expect=[](double value,double reference,double tolerance=128*double(GPU_REAL_EPSILON)) {
        if (!(std::abs(value-reference)<=tolerance))
            throw std::runtime_error("invalid wedge axis, centre normal or face rotation");
    };
    const auto dot=[](const GpuReal* a,const GpuReal* b) {
        return double(a[0])*b[0]+double(a[1])*b[1]+double(a[2])*b[2];
    };
    const auto* m=w.faceTransform;
    expect(dot(w.axis,w.axis),1);
    expect(dot(w.centreNormal,w.centreNormal),1);
    expect(dot(w.axis,w.centreNormal),0);
    for(int i=0;i<3;++i) {
        expect(dot(m+3*i,w.axis),w.axis[i]);
        for(int j=0;j<3;++j) expect(dot(m+3*i,m+3*j),i==j?1:0,rotationError);
    }
    const double determinant=double(m[0])*(double(m[4])*m[8]-double(m[5])*m[7])
        -double(m[1])*(double(m[3])*m[8]-double(m[5])*m[6])
        +double(m[2])*(double(m[3])*m[7]-double(m[4])*m[6]);
    expect(determinant,1,rotationError);
}

// A reflected ensemble is only defined for a single common meridional
// plane and pairs of opposite rotations. It is not implied by "wedge".
inline int wedgeSide(const WedgePatch& ref,const WedgePatch& w) {
    const double combined=wedgeRotationError(ref)+wedgeRotationError(w);
    const auto near=[](double a,double b,double error=256*double(GPU_REAL_EPSILON)) {
        return std::abs(a-b)<=error;
    };
    const int side=ref.centreNormal[0]*w.centreNormal[0]+ref.centreNormal[1]*w.centreNormal[1]
        +ref.centreNormal[2]*w.centreNormal[2]<0?-1:1;
    for(int i=0;i<3;++i) {
        if(!near(ref.centreNormal[i],side*w.centreNormal[i]))
            throw std::runtime_error("noSwirl requires one wedge centre plane");
        for(int j=0;j<3;++j)
            if(!near(ref.faceTransform[3*i+j],w.faceTransform[side>0?3*i+j:3*j+i],combined))
                throw std::runtime_error("noSwirl requires mirrored wedge angles");
    }
    return side;
}

template<class Owners>
inline void validateSingleLayer(const std::vector<WedgePatch>& patches,int n,const Owners& owner) {
    std::vector<unsigned char> seen(n,0);
    for(const auto& w:patches) {
        const unsigned side=wedgeSide(patches.front(),w)>0?1u:2u;
        for(int f=w.begin;f<w.begin+w.count;++f) {
            const int c=owner[f];
            if(c<0 || c>=n || (seen[c]&side))
                throw std::runtime_error("noSwirl requires one face per cell on each wedge side");
            seen[c]|=side;
        }
    }
    for(const auto mask:seen) if(mask!=3)
        throw std::runtime_error("noSwirl requires a single-layer wedge mesh");
}

template<class View>
UGKP_WEDGE_HD inline const WedgePatch* wedgeForFace(const View& v,int face) {
    // Wedges are stored in increasing mesh order. A single layer normally
    // has two records; full 3-D runs have none.
    for(int i=0;i<v.wedgeCount;++i) {
        const auto& w=v.wedges[i];
        if(face<w.begin) break;
        if(w.contains(face)) return &w;
    }
    return nullptr;
}

}} // namespace ugkp::boundary
#undef UGKP_WEDGE_HD

#ifndef CHMT_MATERIALS_STENCILMATH_H
#define CHMT_MATERIALS_STENCILMATH_H
#include "core/Types.H"
namespace chmt {

    struct Symmetric3 {
        PhysicalReal xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    };
    CHMT_HD inline void addLeastSquares(Symmetric3& m, PhysicalVec3& b, PhysicalVec3 dx, PhysicalReal difference) {
        const PhysicalReal d2 = dot(dx, dx);
        if (!finite(d2)||!finite(difference)) { b={undefinedValue(),undefinedValue(),undefinedValue()}; return; }
        if (!(d2>0))return;
        const PhysicalReal w = 1/d2;
        m.xx += w*dx.x*dx.x;
        m.xy += w*dx.x*dx.y;
        m.xz += w*dx.x*dx.z;
        m.yy += w*dx.y*dx.y;
        m.yz += w*dx.y*dx.z;
        m.zz += w*dx.z*dx.z;
        b += dx*(w*difference);
    }
    CHMT_HD inline PhysicalVec3 solveLeastSquares(const Symmetric3& m, PhysicalVec3 rhs,int maximumIterations=32) {

        PhysicalReal a[3][3] = {{m.xx, m.xy, m.xz}, {m.xy, m.yy, m.yz}, {m.xz, m.yz, m.zz}};
        PhysicalReal vectors[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        const PhysicalReal scale = maxValue(m.xx, maxValue(m.yy, m.zz));
        if (!finite(m.xx)||!finite(m.xy)||!finite(m.xz)||!finite(m.yy)||!finite(m.yz)||!finite(m.zz)||!finite(rhs))
            return {undefinedValue(),undefinedValue(),undefinedValue()};
        if (!(scale>0))return {};
        const PhysicalReal roundoff = 8*std::numeric_limits<PhysicalReal>::epsilon()*scale;
        for (int iteration = 0; iteration<maximumIterations; ++iteration) {
            int p = 0, q = 1;
            if (absValue(a[0][2])>absValue(a[p][q])) {
                p = 0;
                q = 2;
            }
            if (absValue(a[1][2])>absValue(a[p][q])) {
                p = 1;
                q = 2;
            }
            const PhysicalReal off = a[p][q];
            if (absValue(off) <= roundoff)break;
            const PhysicalReal tau = (a[q][q]-a[p][p])/(2*off);
            const PhysicalReal t = (tau >= 0?1:-1)/(absValue(tau)+std::sqrt(1+tau*tau));
            const PhysicalReal c = 1/std::sqrt(1+t*t), sn = t*c;
            a[p][p] -= t*off;
            a[q][q] += t*off;
            a[p][q] = a[q][p] = 0;
            for (int k = 0; k<3; ++k)if (k != p && k != q) {
                const PhysicalReal kp = a[k][p], kq = a[k][q];
                a[k][p] = a[p][k] = c*kp-sn*kq;
                a[k][q] = a[q][k] = sn*kp+c*kq;
            }
            for (int k = 0; k<3; ++k) {
                const PhysicalReal kp = vectors[k][p], kq = vectors[k][q];
                vectors[k][p] = c*kp-sn*kq;
                vectors[k][q] = sn*kp+c*kq;
            }
        }
        for(int i=0;i<3;++i)for(int j=0;j<3;++j)if(!finite(a[i][j])||!finite(vectors[i][j]))
            return {undefinedValue(),undefinedValue(),undefinedValue()};
        const PhysicalReal largest = maxValue(a[0][0], maxValue(a[1][1], a[2][2]));
        const PhysicalReal cutoff = 64*std::numeric_limits<PhysicalReal>::epsilon()*largest;
        PhysicalVec3 solution{};
        for (int i = 0; i<3; ++i)if (a[i][i]>cutoff) {
            const PhysicalVec3 direction = {vectors[0][i], vectors[1][i], vectors[2][i]};
            solution += direction*(dot(direction, rhs)/a[i][i]);
        }
        return solution;
    }
    template<class R>
    CHMT_HD inline R barthJespersen(R value,R lower,R upper,R increment){
        if(increment>0)return minValue(R(1),maxValue(R(0),(upper-value)/increment));
        if(increment<0)return minValue(R(1),maxValue(R(0),(lower-value)/increment));
        return R(1);
    }
}
#endif

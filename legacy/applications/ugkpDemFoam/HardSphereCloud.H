#ifndef HardSphereCloud_H
#define HardSphereCloud_H

#include "fvCFD.H"
#include "cyclicPolyPatch.H"
#include "wallPolyPatch.H"
#include "wedgePolyPatch.H"
#include "GpuDragAlgebra.cuh"
#include <omp.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>

namespace Foam
{

namespace hsRng
{
inline uint64_t next(uint64_t& s)
{
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27))*0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
inline double uniform(uint64_t& s)
{
    return double(next(s) >> 11)*(1.0/9007199254740992.0);
}
inline double normal(uint64_t& s)
{
    double u1 = uniform(s);
    if (u1 < 1e-300) u1 = 1e-300;
    const double u2 = uniform(s);
    return std::sqrt(-2.0*std::log(u1))*std::cos(2.0*M_PI*u2);
}
}

struct HsVec
{
    double x, y, z;
};

struct HsHot
{
    double x, y, z, t, ux, uy, uz, r;
};

struct HsNode
{
    double x, y, z, r;
    int next, prev, bucket, k0, k1, k2;
};

inline HsVec hsRot(const double* R, const HsVec& a)
{
    return {R[0]*a.x + R[1]*a.y + R[2]*a.z,
            R[3]*a.x + R[4]*a.y + R[5]*a.z,
            R[6]*a.x + R[7]*a.y + R[8]*a.z};
}

inline HsVec hsRotT(const double* R, const HsVec& a)
{
    return {R[0]*a.x + R[3]*a.y + R[6]*a.z,
            R[1]*a.x + R[4]*a.y + R[7]*a.z,
            R[2]*a.x + R[5]*a.y + R[8]*a.z};
}

class HardSphereCloud
{
public:

    struct StepCounters
    {
        long collisions = 0;
        long wallHits = 0;
        long escaped = 0;
        long injected = 0;
        long lost = 0;
        long events = 0;
        long rebuilds = 0;
        long crossings = 0;
        long stale = 0;
        long maxNeighbours = 0;
    };

    struct PhaseSeconds
    {
        double exchange = 0, collide = 0, predict = 0, events = 0, inject = 0, fraction = 0;
    };

private:

    const fvMesh& mesh_;
    const label nCells_;
    const int nThreads_;

    double rhoS_;
    double parcelMass_;
    double restitution_;
    double timeScaleConstant_;
    double dScale_, dShape_, dMin_, dMax_;
    double solidFraction_;
    label inletPatch_;

    std::vector<int> cellStart_, cellFace_;
    std::vector<double> planeN_, planeC_;
    std::vector<int> faceKind_, faceOther_, faceRot_;
    std::vector<double> faceE_;
    double rot_[3][9];
    int cycCount_;
    double cycN_[2][3], cycC_[2][3];

    std::vector<double> x_, y_, z_, ux_, uy_, uz_, d_, m_, dc_;
    std::vector<double> ex_, ey_, ez_, clock_;
    std::vector<int> cell_;
    std::vector<uint64_t> rng_;
    std::vector<unsigned char> dead_;

    std::vector<double> ax_, ay_, az_, aa_;

    double shell_;
    double sigmaMax_ = 0, cellSize_ = 1;
    std::vector<HsHot> hot_;
    std::vector<HsNode> node_;
    std::vector<uint32_t> counter_, counter2_;
    std::vector<double> evT_;
    std::vector<long> evP_;
    std::vector<signed char> evType_;
    std::vector<int> heap_, heapPos_, prev_, next_, queue_;
    std::vector<std::vector<long>> nbr_;
    std::vector<int> hashHead_;
    uint32_t hashMask_ = 0;
    std::vector<int> crossings_;
    std::vector<int> blockHead_;
    int curBlock_ = 0, nBlocks_ = 1;
    double refTime_ = 0, blockWidth_ = 1, dtStep_ = 0, now_ = 0;
    long nListed_ = 0, nDead_ = 0;
    bool rebuildAll_ = true;

    std::vector<double> cellBuf_;

    std::vector<double> residual_;
    uint64_t injectRng_;

    StepCounters counters_;
    PhaseSeconds seconds_;

    static uint32_t hashBin(const int ix, const int iy, const int iz)
    {
        return uint32_t(ix)*73856093u ^ uint32_t(iy)*19349663u ^ uint32_t(iz)*83492791u;
    }

    double sampleDiameter(const double u) const
    {
        const double lower = dMin_, upper = dMax_, n = dShape_;
        if (upper <= lower || u <= 0) return lower;
        if (u >= 1) return upper;
        const double a = std::pow(lower/dScale_, n);
        const double b = std::pow(upper/dScale_, n);
        const double logRatio = n*std::log(upper/lower);
        const double delta =
            (a > 0 && logRatio < 1) ? a*std::expm1(logRatio) : b - a;
        double d;
        if (delta == 0)
        {
            const double ratio = std::exp(-logRatio);
            d = upper*std::pow(ratio + u*(1 - ratio), 1/n);
        }
        else
        {
            const double increment = -std::log1p(u*std::expm1(-delta));
            d = a > 0
              ? lower*std::exp(std::log1p(increment/a)/n)
              : dScale_*std::pow(increment, 1/n);
        }
        return std::min(std::max(d, lower), upper);
    }

    double coarseDiameter(const double m) const
    {
        return std::cbrt(6.0*m/(M_PI*rhoS_));
    }

    void buildMesh(const dictionary& dict)
    {
        const polyBoundaryMesh& bm = mesh_.boundaryMesh();
        const label nFaces = mesh_.nFaces();
        const label nIF = mesh_.nInternalFaces();
        const labelUList& own = mesh_.faceOwner();
        const labelUList& nei = mesh_.faceNeighbour();
        const vectorField& Cf = mesh_.faceCentres();
        const vectorField& Sf = mesh_.faceAreas();
        const vectorField& C = mesh_.cellCentres();

        faceKind_.assign(nFaces, 0);
        faceOther_.assign(nFaces, -1);
        faceRot_.assign(nFaces, 0);
        faceE_.assign(nFaces, 0.0);
        for (label f = 0; f < nIF; ++f) faceOther_[f] = -1;

        for (int r = 0; r < 3; ++r)
        {
            for (int k = 0; k < 9; ++k) rot_[r][k] = (k % 4 == 0) ? 1.0 : 0.0;
        }

        const dictionary& wallDict = dict.subDict("particleWallCoeffs");
        const scalar eDefault = wallDict.lookup<scalar>("default");

        labelList periodic;
        forAll(bm, pi)
        {
            if (isA<wedgePolyPatch>(bm[pi]) || isA<cyclicPolyPatch>(bm[pi])) periodic.append(pi);
        }
        if (periodic.size() != 0 && periodic.size() != 2)
        {
            FatalErrorInFunction << "expected two periodic sector patches" << exit(FatalError);
        }
        double planeAngle[2] = {0, 0};
        forAll(periodic, k)
        {
            const polyPatch& pp = bm[periodic[k]];
            vector nsum = Zero;
            vector csum = Zero;
            forAll(pp, i)
            {
                nsum += Sf[pp.start() + i];
                csum += Cf[pp.start() + i];
            }
            nsum /= mag(nsum);
            csum /= pp.size();
            planeAngle[k] = std::atan2(csum.z(), csum.y());
            cycN_[k][0] = nsum.x(); cycN_[k][1] = nsum.y(); cycN_[k][2] = nsum.z();
            cycC_[k][0] = csum.x(); cycC_[k][1] = csum.y(); cycC_[k][2] = csum.z();
        }
        forAll(periodic, k)
        {
            const double th = planeAngle[1 - k] - planeAngle[k];
            double* R = rot_[k + 1];
            R[0] = 1; R[1] = 0; R[2] = 0;
            R[3] = 0; R[4] = std::cos(th); R[5] = -std::sin(th);
            R[6] = 0; R[7] = std::sin(th); R[8] = std::cos(th);
            const polyPatch& pp = bm[periodic[k]];
            const polyPatch& np = bm[periodic[1 - k]];
            const labelUList& npCells = np.faceCells();
            std::vector<int> faceOfCell(nCells_, -1);
            forAll(np, i) faceOfCell[npCells[i]] = np.start() + i;
            forAll(pp, i)
            {
                const label f = pp.start() + i;
                const point a = Cf[f];
                const HsVec ta = hsRot(R, {a.x(), a.y(), a.z()});
                label target = -1;
                const int g = faceOfCell[own[f]];
                if (g >= 0)
                {
                    const point b = Cf[g];
                    const double err = std::sqrt(sqr(ta.x - b.x()) + sqr(ta.y - b.y()) + sqr(ta.z - b.z()));
                    if (err <= 1e-6*mag(b) + 1e-9) target = own[f];
                }
                if (target < 0)
                {
                    double best = great;
                    forAll(np, q)
                    {
                        const point b = Cf[np.start() + q];
                        const double err = sqr(ta.x - b.x()) + sqr(ta.y - b.y()) + sqr(ta.z - b.z());
                        if (err < best)
                        {
                            best = err;
                            target = npCells[q];
                        }
                    }
                }
                faceKind_[f] = 3;
                faceRot_[f] = k + 1;
                faceOther_[f] = target;
            }
        }
        cycCount_ = periodic.size();

        forAll(bm, pi)
        {
            const polyPatch& pp = bm[pi];
            if (findIndex(periodic, pi) < 0)
            {
                const scalar e = wallDict.lookupOrDefault<scalar>(pp.name(), eDefault);
                forAll(pp, i)
                {
                    const label f = pp.start() + i;
                    faceKind_[f] = e > 0 ? 1 : 2;
                    faceE_[f] = e;
                }
            }
        }

        cellStart_.assign(nCells_ + 1, 0);
        for (label f = 0; f < nFaces; ++f)
        {
            ++cellStart_[own[f] + 1];
            if (f < nIF) ++cellStart_[nei[f] + 1];
        }
        for (label c = 0; c < nCells_; ++c) cellStart_[c + 1] += cellStart_[c];
        cellFace_.assign(cellStart_[nCells_], 0);
        planeN_.assign(3*cellStart_[nCells_], 0);
        planeC_.assign(3*cellStart_[nCells_], 0);
        std::vector<int> fill(cellStart_.begin(), cellStart_.end() - 1);
        auto add = [&](const label c, const label f, const double sign)
        {
            const int k = fill[c]++;
            cellFace_[k] = f;
            const vector n = sign*Sf[f]/mag(Sf[f]);
            planeN_[3*k] = n.x(); planeN_[3*k + 1] = n.y(); planeN_[3*k + 2] = n.z();
            planeC_[3*k] = Cf[f].x(); planeC_[3*k + 1] = Cf[f].y(); planeC_[3*k + 2] = Cf[f].z();
        };
        for (label f = 0; f < nFaces; ++f)
        {
            add(own[f], f, 1.0);
            if (f < nIF) add(nei[f], f, -1.0);
        }
        (void)C;
    }

    int otherCell(const int f, const int c) const
    {
        const labelUList& own = mesh_.faceOwner();
        return own[f] == c ? mesh_.faceNeighbour()[f] : own[f];
    }

    bool inside(const int c, const double* p) const
    {
        for (int k = cellStart_[c]; k < cellStart_[c + 1]; ++k)
        {
            const double* n = &planeN_[3*k];
            const double* q = &planeC_[3*k];
            if (n[0]*(p[0] - q[0]) + n[1]*(p[1] - q[1]) + n[2]*(p[2] - q[2]) > 1e-12) return false;
        }
        return true;
    }

    void resizeScratch()
    {
        const size_t n = x_.size();
        ax_.resize(n); ay_.resize(n); az_.resize(n); aa_.resize(n);
        dead_.resize(n, 0);
        hot_.resize(n);
        node_.resize(n, HsNode{0, 0, 0, 0, -1, -1, -1, 0, 0, 0});
        counter_.resize(n, 0); counter2_.resize(n, 0);
        evT_.resize(n); evP_.resize(n); evType_.resize(n, -1);
        heapPos_.resize(n, -1);
        prev_.resize(n, -1); next_.resize(n, -1); queue_.resize(n, -1);
        nbr_.resize(n);
        crossings_.resize(n, 0);
    }

    void push(double px, double py, double pz, double vx, double vy, double vz,
              double d, double m, int c, uint64_t seed)
    {
        x_.push_back(px); y_.push_back(py); z_.push_back(pz);
        ux_.push_back(vx); uy_.push_back(vy); uz_.push_back(vz);
        d_.push_back(d); m_.push_back(m); dc_.push_back(coarseDiameter(m));
        uint64_t s = seed;
        ex_.push_back(hsRng::normal(s)); ey_.push_back(hsRng::normal(s)); ez_.push_back(hsRng::normal(s));
        clock_.push_back(0);
        cell_.push_back(c);
        rng_.push_back(s);
        dead_.push_back(0);
    }

    static int inverseRot(const int r)
    {
        return r == 0 ? 0 : 3 - r;
    }

    void cellKey(const double x, const double y, const double z, int* k) const
    {
        k[0] = int(std::floor(x/cellSize_));
        k[1] = int(std::floor(y/cellSize_));
        k[2] = int(std::floor(z/cellSize_));
    }

    int bucketOf(const int kx, const int ky, const int kz) const
    {
        return int(((hashBin(kx, ky, 0) << 3) | uint32_t(kz & 7)) & hashMask_);
    }

    void hashInsert(const long i)
    {
        HsNode& nd = node_[i];
        int k[3];
        cellKey(nd.x, nd.y, nd.z, k);
        nd.k0 = k[0]; nd.k1 = k[1]; nd.k2 = k[2];
        const int h = bucketOf(k[0], k[1], k[2]);
        nd.bucket = h;
        nd.prev = -1;
        nd.next = hashHead_[h];
        if (nd.next >= 0) node_[nd.next].prev = int(i);
        hashHead_[h] = int(i);
    }

    void hashRemove(const long i)
    {
        HsNode& nd = node_[i];
        if (nd.bucket < 0) return;
        if (nd.prev >= 0) node_[nd.prev].next = nd.next;
        else hashHead_[nd.bucket] = nd.next;
        if (nd.next >= 0) node_[nd.next].prev = nd.prev;
        nd.bucket = nd.prev = nd.next = -1;
    }

    void neighbourSearch(const long i, std::vector<long>& out) const
    {
        const HsNode& ni = node_[i];
        const HsVec c{ni.x, ni.y, ni.z};
        bool nearPlane = false;
        for (int k = 0; k < cycCount_; ++k)
        {
            const double s = (c.x - cycC_[k][0])*cycN_[k][0] + (c.y - cycC_[k][1])*cycN_[k][1]
                + (c.z - cycC_[k][2])*cycN_[k][2];
            if (s > -1.01*cellSize_) nearPlane = true;
        }
        const int nr = nearPlane ? cycCount_ + 1 : 1;
        for (int r = 0; r < nr; ++r)
        {
            const HsVec q = r == 0 ? c : hsRotT(rot_[r], c);
            int k[3];
            cellKey(q.x, q.y, q.z, k);
            for (int a = -1; a <= 1; ++a)
            for (int b = -1; b <= 1; ++b)
            for (int g = -1; g <= 1; ++g)
            {
                const int bx = k[0] + a, by = k[1] + b, bz = k[2] + g;
                for (int j = hashHead_[bucketOf(bx, by, bz)]; j >= 0; j = node_[j].next)
                {
                    const HsNode& nj = node_[j];
                    if (nj.k0 != bx || nj.k1 != by || nj.k2 != bz || j == i) continue;
                    const double reach = shell_*(ni.r + nj.r);
                    const double dx = nj.x - q.x, dy = nj.y - q.y, dz = nj.z - q.z;
                    if (dx*dx + dy*dy + dz*dz < reach*reach) out.push_back(3*long(j) + r);
                }
            }
        }
    }

    void dropFromNeighbours(const long i)
    {
        for (const long e : nbr_[i])
        {
            std::vector<long>& lj = nbr_[e/3];
            const long key = 3*i + inverseRot(int(e % 3));
            for (size_t a = 0; a < lj.size(); ++a)
            {
                if (lj[a] == key)
                {
                    lj[a] = lj.back();
                    lj.pop_back();
                    break;
                }
            }
        }
        nbr_[i].clear();
    }

    void makeNeighbourList(const long i)
    {
        dropFromNeighbours(i);
        hashRemove(i);
        HsNode& nd = node_[i];
        nd.x = hot_[i].x; nd.y = hot_[i].y; nd.z = hot_[i].z; nd.r = hot_[i].r;
        hashInsert(i);
        neighbourSearch(i, nbr_[i]);
        for (const long e : nbr_[i]) nbr_[e/3].push_back(3*i + inverseRot(int(e % 3)));
        counters_.maxNeighbours = std::max(counters_.maxNeighbours, long(nbr_[i].size()));
        ++counters_.rebuilds;
    }

    void loadHot()
    {
        const long n = long(x_.size());
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i)
        {
            HsHot& h = hot_[i];
            h.x = x_[i]; h.y = y_[i]; h.z = z_[i]; h.t = 0;
            h.ux = ux_[i]; h.uy = uy_[i]; h.uz = uz_[i];
            h.r = 0.5*dc_[i];
        }
    }

    void storeHot(const double dt)
    {
        const long n = long(x_.size());
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < n; ++i)
        {
            const HsHot& h = hot_[i];
            const double s = dead_[i] ? 0.0 : dt - h.t;
            x_[i] = h.x + h.ux*s; y_[i] = h.y + h.uy*s; z_[i] = h.z + h.uz*s;
            ux_[i] = h.ux; uy_[i] = h.uy; uz_[i] = h.uz;
        }
    }

    void fullRebuild()
    {
        const long n = long(x_.size());
        sigmaMax_ = 0;
        for (long i = 0; i < n; ++i) if (!dead_[i]) sigmaMax_ = std::max(sigmaMax_, dc_[i]);
        cellSize_ = std::max(shell_*sigmaMax_, 1e-12);
        uint32_t size = 8;
        while (size < uint32_t(2*n + 16)) size <<= 1;
        hashMask_ = size - 1;
        hashHead_.assign(size, -1);
        for (long i = 0; i < n; ++i)
        {
            counter_[i] = 0;
            queue_[i] = -1;
            node_[i].bucket = -1;
            nbr_[i].clear();
            if (dead_[i]) continue;
            HsNode& nd = node_[i];
            nd.x = hot_[i].x; nd.y = hot_[i].y; nd.z = hot_[i].z; nd.r = hot_[i].r;
            hashInsert(i);
        }
        long maxNb = 0;
        #pragma omp parallel for schedule(dynamic, 1024) reduction(max:maxNb)
        for (long i = 0; i < n; ++i)
        {
            if (dead_[i]) continue;
            neighbourSearch(i, nbr_[i]);
            maxNb = std::max(maxNb, long(nbr_[i].size()));
        }
        counters_.maxNeighbours = std::max(counters_.maxNeighbours, maxNb);
        nListed_ = n;
    }

    void update(const long i)
    {
        HsHot& h = hot_[i];
        const double s = now_ - h.t;
        h.x += h.ux*s; h.y += h.uy*s; h.z += h.uz*s;
        h.t = now_;
    }

    void findEvents(const long i)
    {
        const HsHot& h = hot_[i];
        const HsNode& nd = node_[i];
        const double s = now_ - h.t;
        const double xi = h.x + h.ux*s, yi = h.y + h.uy*s, zi = h.z + h.uz*s;
        const double ux = h.ux, uy = h.uy, uz = h.uz;
        const double v2 = ux*ux + uy*uy + uz*uz;
        double best = std::numeric_limits<double>::infinity();
        int type = -1;
        long partner = -1;
        if (v2 > 0)
        {
            const double dx = xi - nd.x, dy = yi - nd.y, dz = zi - nd.z;
            const double b = dx*ux + dy*uy + dz*uz;
            const double md = (shell_ - 1)*h.r;
            const double disc = b*b - v2*(dx*dx + dy*dy + dz*dz - md*md);
            best = std::max((-b + std::sqrt(std::max(disc, 0.0)))/v2, 0.0);
            type = 1;
        }
        const int c = cell_[i];
        for (int k = cellStart_[c]; k < cellStart_[c + 1]; ++k)
        {
            const double* n = &planeN_[3*k];
            const double dn = n[0]*ux + n[1]*uy + n[2]*uz;
            if (dn <= 0) continue;
            const double* q = &planeC_[3*k];
            const double d0 = n[0]*(xi - q[0]) + n[1]*(yi - q[1]) + n[2]*(zi - q[2]);
            const double t = d0 >= 0 ? 0.0 : -d0/dn;
            if (t < best)
            {
                best = t;
                type = 2;
                partner = k;
            }
        }
        for (const long e : nbr_[i])
        {
            const HsHot& p = hot_[e/3];
            const int r = int(e % 3);
            const double sj = now_ - p.t;
            HsVec pj{p.x + p.ux*sj, p.y + p.uy*sj, p.z + p.uz*sj};
            HsVec vj{p.ux, p.uy, p.uz};
            if (r)
            {
                pj = hsRot(rot_[r], pj);
                vj = hsRot(rot_[r], vj);
            }
            const double rx = xi - pj.x, ry = yi - pj.y, rz = zi - pj.z;
            const double wx = ux - vj.x, wy = uy - vj.y, wz = uz - vj.z;
            const double b = rx*wx + ry*wy + rz*wz;
            if (b >= 0) continue;
            const double md = h.r + p.r;
            const double A = md*md - (rx*rx + ry*ry + rz*rz);
            if (2*b*best > A) continue;
            const double w2 = wx*wx + wy*wy + wz*wz;
            const double disc = b*b + w2*A;
            if (disc < 0) continue;
            const double t = std::max((-b - std::sqrt(disc))/w2, 0.0);
            if (t < best)
            {
                best = t;
                type = 0;
                partner = e;
            }
        }
        evType_[i] = (signed char)type;
        evT_[i] = now_ + best;
        evP_[i] = partner;
        if (type == 0) counter2_[i] = counter_[partner/3];
    }

    bool earlier(const int a, const int b) const
    {
        return evT_[a] < evT_[b] || (evT_[a] == evT_[b] && a < b);
    }

    void heapSwap(const int a, const int b)
    {
        std::swap(heap_[a], heap_[b]);
        heapPos_[heap_[a]] = a;
        heapPos_[heap_[b]] = b;
    }

    void heapUp(int k)
    {
        while (k > 0)
        {
            const int p = (k - 1)/2;
            if (!earlier(heap_[k], heap_[p])) break;
            heapSwap(k, p);
            k = p;
        }
    }

    void heapDown(int k)
    {
        const int n = int(heap_.size());
        while (true)
        {
            const int l = 2*k + 1, r = l + 1;
            int m = k;
            if (l < n && earlier(heap_[l], heap_[m])) m = l;
            if (r < n && earlier(heap_[r], heap_[m])) m = r;
            if (m == k) break;
            heapSwap(k, m);
            k = m;
        }
    }

    void heapPush(const int i)
    {
        heapPos_[i] = int(heap_.size());
        heap_.push_back(i);
        heapUp(heapPos_[i]);
    }

    void heapRemove(const int i)
    {
        const int k = heapPos_[i];
        const int last = heap_.back();
        heap_.pop_back();
        if (k < int(heap_.size()))
        {
            heap_[k] = last;
            heapPos_[last] = k;
            heapDown(k);
            heapUp(heapPos_[last]);
        }
    }

    void queueAdd(const int i)
    {
        queue_[i] = -1;
        if (evType_[i] < 0 || !(evT_[i] < dtStep_)) return;
        const double d = evT_[i] - refTime_;
        int b = d < blockWidth_ ? curBlock_ : curBlock_ + int(d/blockWidth_);
        if (b >= nBlocks_) b = nBlocks_ - 1;
        if (b <= curBlock_)
        {
            heapPush(i);
            queue_[i] = curBlock_;
            return;
        }
        prev_[i] = -1;
        next_[i] = blockHead_[b];
        if (blockHead_[b] >= 0) prev_[blockHead_[b]] = i;
        blockHead_[b] = i;
        queue_[i] = b;
    }

    void queueRemove(const int i)
    {
        const int b = queue_[i];
        if (b < 0) return;
        if (b == curBlock_) heapRemove(i);
        else
        {
            if (prev_[i] >= 0) next_[prev_[i]] = next_[i];
            else blockHead_[b] = next_[i];
            if (next_[i] >= 0) prev_[next_[i]] = prev_[i];
        }
        queue_[i] = -1;
    }

    int queuePop()
    {
        while (heap_.empty())
        {
            if (curBlock_ + 1 >= nBlocks_) return -1;
            ++curBlock_;
            refTime_ += blockWidth_;
            int i = blockHead_[curBlock_];
            blockHead_[curBlock_] = -1;
            while (i >= 0)
            {
                const int nx = next_[i];
                heapPush(i);
                queue_[i] = curBlock_;
                i = nx;
            }
        }
        const int i = heap_[0];
        heapRemove(i);
        queue_[i] = -1;
        return i;
    }

    void kill(const long i)
    {
        dead_[i] = 1;
        m_[i] = 0;
        ++counter_[i];
        dropFromNeighbours(i);
        hashRemove(i);
        evType_[i] = -1;
        ++nDead_;
    }

    void faceEvent(const long i)
    {
        update(i);
        const int k = int(evP_[i]);
        const int f = cellFace_[k];
        const int kind = faceKind_[f];
        ++counters_.crossings;
        HsHot& h = hot_[i];
        if (++crossings_[i] > 1000)
        {
            const label found = mesh_.findCell(point(h.x, h.y, h.z));
            if (found < 0)
            {
                ++counters_.lost;
                kill(i);
                return;
            }
            cell_[i] = found;
            crossings_[i] = 0;
        }
        else if (kind == 0)
        {
            cell_[i] = otherCell(f, cell_[i]);
        }
        else if (kind == 1)
        {
            const double* n = &planeN_[3*k];
            const double e = faceE_[f];
            const double un = h.ux*n[0] + h.uy*n[1] + h.uz*n[2];
            if (un > 0)
            {
                h.ux -= (1 + e)*un*n[0];
                h.uy -= (1 + e)*un*n[1];
                h.uz -= (1 + e)*un*n[2];
            }
            ++counter_[i];
            ++counters_.wallHits;
        }
        else if (kind == 2)
        {
            ++counters_.escaped;
            kill(i);
            return;
        }
        else
        {
            const double* R = rot_[faceRot_[f]];
            const HsVec a = hsRot(R, {h.x, h.y, h.z});
            const HsVec u = hsRot(R, {h.ux, h.uy, h.uz});
            const HsVec ee = hsRot(R, {ex_[i], ey_[i], ez_[i]});
            h.x = a.x; h.y = a.y; h.z = a.z;
            h.ux = u.x; h.uy = u.y; h.uz = u.z;
            ex_[i] = ee.x; ey_[i] = ee.y; ez_[i] = ee.z;
            cell_[i] = faceOther_[f];
            ++counter_[i];
            makeNeighbourList(i);
        }
        findEvents(i);
        queueAdd(int(i));
    }

    void collisionEvent(const long i)
    {
        const long e = evP_[i];
        const long j = e/3;
        const int r = int(e % 3);
        if (dead_[j] || counter2_[i] != counter_[j])
        {
            ++counters_.stale;
            findEvents(i);
            queueAdd(int(i));
            return;
        }
        update(i);
        update(j);
        HsHot& hi = hot_[i];
        HsHot& hj = hot_[j];
        HsVec pj{hj.x, hj.y, hj.z};
        HsVec vj{hj.ux, hj.uy, hj.uz};
        if (r)
        {
            pj = hsRot(rot_[r], pj);
            vj = hsRot(rot_[r], vj);
        }
        double nx = pj.x - hi.x, ny = pj.y - hi.y, nz = pj.z - hi.z;
        const double len = std::sqrt(nx*nx + ny*ny + nz*nz);
        if (len > 0)
        {
            nx /= len; ny /= len; nz /= len;
            const double vn = (hi.ux - vj.x)*nx + (hi.uy - vj.y)*ny + (hi.uz - vj.z)*nz;
            if (vn > 0)
            {
                const double mi = m_[i], mj = m_[j];
                const double J = (1 + restitution_)*mi*mj/(mi + mj)*vn;
                hi.ux -= J/mi*nx; hi.uy -= J/mi*ny; hi.uz -= J/mi*nz;
                HsVec dj{J/mj*nx, J/mj*ny, J/mj*nz};
                if (r) dj = hsRotT(rot_[r], dj);
                hj.ux += dj.x; hj.uy += dj.y; hj.uz += dj.z;
                ++counters_.collisions;
            }
        }
        ++counter_[i];
        ++counter_[j];
        queueRemove(int(j));
        findEvents(i);
        queueAdd(int(i));
        findEvents(j);
        queueAdd(int(j));
    }

public:

    HardSphereCloud(const fvMesh& mesh, const dictionary& dict)
    :
        mesh_(mesh),
        nCells_(mesh.nCells()),
        nThreads_(omp_get_max_threads()),
        rhoS_(dict.lookup<scalar>("rhoS")),
        parcelMass_(dict.lookup<scalar>("parcelMass")),
        restitution_(dict.lookup<scalar>("restitution")),
        timeScaleConstant_(dict.lookup<scalar>("timeScaleConstant")),
        dScale_(dict.lookup<scalar>("dS")),
        dShape_(dict.lookup<scalar>("dn")),
        dMin_(dict.lookup<scalar>("dMin")),
        dMax_(dict.lookup<scalar>("dMax")),
        solidFraction_(dict.lookup<scalar>("inletSolidFraction")),
        inletPatch_(mesh.boundaryMesh().findPatchID(word(dict.lookup("inletPatch")))),
        injectRng_(dict.lookup<label>("seed"))
    {
        shell_ = dict.lookupOrDefault<scalar>("neighbourShell", 1.5);
        buildMesh(dict);
        mesh_.findCell(mesh_.cellCentres()[0]);
        residual_.assign(mesh.boundaryMesh()[inletPatch_].size(), 0.0);
    }

    label size() const
    {
        return label(long(x_.size()) - nDead_);
    }

    const StepCounters& counters() const
    {
        return counters_;
    }

    PhaseSeconds& seconds()
    {
        return seconds_;
    }

    void readUgkp(const fileName& file, const fileName& residualFile, const bool thermalize)
    {
        std::ifstream is(file.c_str(), std::ios::binary);
        if (!is.good())
        {
            FatalErrorInFunction << "cannot open " << file << exit(FatalError);
        }
        std::string tag;
        long n = 0, chunk = 0;
        is >> tag >> n >> chunk;
        is.get();
        const bool fp32 = (tag == "FP32");
        x_.clear();
        std::vector<double> buf[10];
        std::vector<int> cellId, status;
        std::vector<uint64_t> rng, orig;
        std::vector<double> heat;
        long done = 0, skipped = 0;
        std::vector<long> stat(4, 0);
        while (done < n)
        {
            uint32_t count = 0;
            is.read(reinterpret_cast<char*>(&count), sizeof(count));
            for (int k = 0; k < 10; ++k)
            {
                buf[k].resize(count);
                is.read(reinterpret_cast<char*>(buf[k].data()), count*sizeof(double));
            }
            cellId.resize(count); status.resize(count); rng.resize(count); orig.resize(count);
            is.read(reinterpret_cast<char*>(cellId.data()), count*sizeof(int));
            is.read(reinterpret_cast<char*>(status.data()), count*sizeof(int));
            is.read(reinterpret_cast<char*>(rng.data()), count*sizeof(uint64_t));
            is.read(reinterpret_cast<char*>(orig.data()), count*sizeof(uint64_t));
            if (fp32)
            {
                heat.resize(count);
                is.read(reinterpret_cast<char*>(heat.data()), count*sizeof(double));
            }
            if (!is.good())
            {
                FatalErrorInFunction << "truncated " << file << exit(FatalError);
            }
            for (uint32_t a = 0; a < count; ++a)
            {
                stat[std::min(std::max(status[a], 0), 3)]++;
                if (status[a] != 1)
                {
                    ++skipped;
                    continue;
                }
                uint64_t s = orig[a]*0x9E3779B97F4A7C15ULL + 12345;
                double vx = buf[3][a], vy = buf[4][a], vz = buf[5][a];
                const double theta = buf[7][a];
                if (thermalize && theta > 0)
                {
                    const double sd = std::sqrt(theta);
                    vx += sd*hsRng::normal(s);
                    vy += sd*hsRng::normal(s);
                    vz += sd*hsRng::normal(s);
                }
                int c = cellId[a];
                const double p[3] = {buf[0][a], buf[1][a], buf[2][a]};
                if (c < 0 || c >= nCells_ || !inside(c, p))
                {
                    const label f = mesh_.findCell(point(p[0], p[1], p[2]));
                    if (f >= 0) c = f;
                }
                if (c < 0)
                {
                    ++skipped;
                    continue;
                }
                push(p[0], p[1], p[2], vx, vy, vz, buf[8][a], buf[9][a], c, s);
            }
            done += count;
        }
        resizeScratch();
        Info<< "HardSphereCloud: read " << n << " UGKP particles, status counts "
            << stat[0] << ' ' << stat[1] << ' ' << stat[2] << ' ' << stat[3]
            << ", loaded " << x_.size() << ", skipped " << skipped << endl;

        std::ifstream rs(residualFile.c_str());
        if (rs.good())
        {
            long nr = 0;
            rs >> nr;
            const polyPatch& pp = mesh_.boundaryMesh()[inletPatch_];
            long used = 0;
            for (long k = 0; k < nr; ++k)
            {
                long f = 0;
                double r = 0;
                rs >> f >> r;
                long local = -1;
                if (f >= pp.start() && f < pp.start() + pp.size()) local = f - pp.start();
                else if (f >= 0 && f < pp.size()) local = f;
                if (local >= 0)
                {
                    residual_[local] = r;
                    ++used;
                }
            }
            Info<< "HardSphereCloud: inlet residual entries " << nr << ", applied " << used << endl;
        }
    }

    void readOwn(const fileName& file)
    {
        std::ifstream is(file.c_str(), std::ios::binary);
        if (!is.good())
        {
            FatalErrorInFunction << "cannot open " << file << exit(FatalError);
        }
        long n = 0;
        is.read(reinterpret_cast<char*>(&n), sizeof(n));
        auto rd = [&](auto& v)
        {
            v.resize(n);
            is.read(reinterpret_cast<char*>(v.data()), n*sizeof(v[0]));
        };
        rd(x_); rd(y_); rd(z_); rd(ux_); rd(uy_); rd(uz_); rd(d_); rd(m_);
        rd(ex_); rd(ey_); rd(ez_); rd(clock_); rd(cell_); rd(rng_);
        long nr = 0;
        is.read(reinterpret_cast<char*>(&nr), sizeof(nr));
        residual_.resize(nr);
        is.read(reinterpret_cast<char*>(residual_.data()), nr*sizeof(double));
        is.read(reinterpret_cast<char*>(&injectRng_), sizeof(injectRng_));
        dc_.resize(n);
        for (long i = 0; i < n; ++i) dc_[i] = coarseDiameter(m_[i]);
        dead_.assign(n, 0);
        resizeScratch();
        Info<< "HardSphereCloud: read " << n << " particles from " << file << endl;
    }

    void write(const fileName& file) const
    {
        std::ofstream os(file.c_str(), std::ios::binary | std::ios::trunc);
        const long n = long(x_.size());
        os.write(reinterpret_cast<const char*>(&n), sizeof(n));
        auto wr = [&](const auto& v)
        {
            os.write(reinterpret_cast<const char*>(v.data()), n*sizeof(v[0]));
        };
        wr(x_); wr(y_); wr(z_); wr(ux_); wr(uy_); wr(uz_); wr(d_); wr(m_);
        wr(ex_); wr(ey_); wr(ez_); wr(clock_); wr(cell_); wr(rng_);
        const long nr = long(residual_.size());
        os.write(reinterpret_cast<const char*>(&nr), sizeof(nr));
        os.write(reinterpret_cast<const char*>(residual_.data()), nr*sizeof(double));
        os.write(reinterpret_cast<const char*>(&injectRng_), sizeof(injectRng_));
    }

    void solidVolume(scalarField& mass, vectorField& mom, scalarField& ke) const
    {
        mass = 0;
        mom = Zero;
        ke = 0;
        const long n = long(x_.size());
        for (long i = 0; i < n; ++i)
        {
            const int c = cell_[i];
            mass[c] += m_[i];
            mom[c] += m_[i]*vector(ux_[i], uy_[i], uz_[i]);
            ke[c] += 0.5*m_[i]*(ux_[i]*ux_[i] + uy_[i]*uy_[i] + uz_[i]*uz_[i]);
        }
    }

    void solidFraction(scalarField& eps)
    {
        const double t0 = omp_get_wtime();
        const long n = long(x_.size());
        cellBuf_.assign(size_t(nThreads_)*nCells_, 0.0);
        #pragma omp parallel
        {
            double* b = &cellBuf_[size_t(omp_get_thread_num())*nCells_];
            #pragma omp for schedule(static)
            for (long i = 0; i < n; ++i) b[cell_[i]] += m_[i];
        }
        const scalarField& V = mesh_.V();
        #pragma omp parallel for schedule(static)
        for (label c = 0; c < nCells_; ++c)
        {
            double s = 0;
            for (int t = 0; t < nThreads_; ++t) s += cellBuf_[size_t(t)*nCells_ + c];
            eps[c] = s/(rhoS_*V[c]);
        }
        seconds_.fraction += omp_get_wtime() - t0;
    }

    void exchange
    (
        const double dt,
        const scalarField& rhoG,
        const vectorField& UG,
        const scalarField& muG,
        const scalarField& kG,
        const scalarField& omegaG,
        const vectorField& spinG,
        const scalarField& alphaG,
        vectorField& rhoU,
        scalarField& rhoE
    )
    {
        const double t0 = omp_get_wtime();
        const long n = long(x_.size());
        const scalarField& V = mesh_.V();
        const int stride = 4;
        cellBuf_.assign(size_t(nThreads_)*nCells_*stride, 0.0);
        const double C = timeScaleConstant_;
        const double rhoS = rhoS_;

        #pragma omp parallel
        {
            double* b = &cellBuf_[size_t(omp_get_thread_num())*nCells_*stride];
            #pragma omp for schedule(static)
            for (long i = 0; i < n; ++i)
            {
                const int c = cell_[i];
                const double k = kG[c], om = omegaG[c];
                const double intensity = (k > 0 && om > 0) ? std::sqrt(2.0*k/3.0) : 0.0;
                const double step = om > 0 ? dt*0.045*om/C : 0.0;
                double gx = UG[c].x(), gy = UG[c].y(), gz = UG[c].z();
                if (intensity > 0)
                {
                    gx += intensity*ex_[i];
                    gy += intensity*ey_[i];
                    gz += intensity*ez_[i];
                    clock_[i] += step;
                    if (clock_[i] >= 1.0)
                    {
                        clock_[i] -= std::floor(clock_[i]);
                        ex_[i] = hsRng::normal(rng_[i]);
                        ey_[i] = hsRng::normal(rng_[i]);
                        ez_[i] = hsRng::normal(rng_[i]);
                    }
                }
                const double rx = gx - ux_[i], ry = gy - uy_[i], rz = gz - uz_[i];
                const double slip = std::sqrt(rx*rx + ry*ry + rz*rz);
                const double rho = rhoG[c];
                const double mu = std::max(muG[c], 1e-30);
                const double d = std::max(d_[i], 1e-12);
                const double rate = std::max
                (
                    ugkwpGpuDragAlgebra::fshChtSchillerNaumannInverseRelaxationTime(rho, mu, rhoS, d, slip),
                    0.0
                );
                const double a = -std::expm1(-rate*dt);
                const double j = rate > 0 ? a/rate : dt;
                double dx = a*rx, dy = a*ry, dz = a*rz;
                const vector& w = spinG[c];
                const double spin = mag(w);
                if (slip > 0 && spin > 0 && rho > 0)
                {
                    const double reP = rho*d*slip/mu;
                    const double reG = rho*d*d*spin/mu;
                    const double beta = 0.5*reG/reP;
                    const double corr = reP <= 40
                      ? (1 - 0.3314*std::sqrt(beta))*std::exp(-reP/10) + 0.3314*std::sqrt(beta)
                      : 0.0524*std::sqrt(beta*reP);
                    const double scale = 3.0844*corr*std::sqrt(rho*mu/spin)/(rhoS*d);
                    const double lx = scale*(ry*w.z() - rz*w.y());
                    const double ly = scale*(rz*w.x() - rx*w.z());
                    const double lz = scale*(rx*w.y() - ry*w.x());
                    if (std::isfinite(lx) && std::isfinite(ly) && std::isfinite(lz))
                    {
                        dx += j*lx; dy += j*ly; dz += j*lz;
                    }
                }
                ax_[i] = dx; ay_[i] = dy; az_[i] = dz; aa_[i] = a;
                const double m = m_[i];
                double* q = b + size_t(c)*stride;
                q[0] += m*a;
                q[1] -= m*dx;
                q[2] -= m*dy;
                q[3] -= m*dz;
            }
        }

        std::vector<double> gasDu(3*nCells_, 0.0);
        #pragma omp parallel for schedule(static)
        for (label c = 0; c < nCells_; ++c)
        {
            double s[4] = {0, 0, 0, 0};
            for (int t = 0; t < nThreads_; ++t)
            {
                const double* q = &cellBuf_[(size_t(t)*nCells_ + c)*stride];
                s[0] += q[0]; s[1] += q[1]; s[2] += q[2]; s[3] += q[3];
            }
            if (s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0) continue;
            const double mg = alphaG[c]*V[c]*rhoG[c];
            const double inv = 1.0/(mg + s[0]);
            gasDu[3*c] = s[1]*inv;
            gasDu[3*c + 1] = s[2]*inv;
            gasDu[3*c + 2] = s[3]*inv;
            rhoU[c].x() += rhoG[c]*gasDu[3*c];
            rhoU[c].y() += rhoG[c]*gasDu[3*c + 1];
            rhoU[c].z() += rhoG[c]*gasDu[3*c + 2];
        }

        cellBuf_.assign(size_t(nThreads_)*nCells_, 0.0);
        #pragma omp parallel
        {
            double* b = &cellBuf_[size_t(omp_get_thread_num())*nCells_];
            #pragma omp for schedule(static)
            for (long i = 0; i < n; ++i)
            {
                const int c = cell_[i];
                const double a = aa_[i];
                const double ux = ux_[i], uy = uy_[i], uz = uz_[i];
                const double vx = ux + ax_[i] + a*gasDu[3*c];
                const double vy = uy + ay_[i] + a*gasDu[3*c + 1];
                const double vz = uz + az_[i] + a*gasDu[3*c + 2];
                ux_[i] = vx; uy_[i] = vy; uz_[i] = vz;
                b[c] += m_[i]*0.5*((vx + ux)*(vx - ux) + (vy + uy)*(vy - uy) + (vz + uz)*(vz - uz));
            }
        }
        #pragma omp parallel for schedule(static)
        for (label c = 0; c < nCells_; ++c)
        {
            double q = 0;
            for (int t = 0; t < nThreads_; ++t) q += cellBuf_[size_t(t)*nCells_ + c];
            if (q != 0) rhoE[c] -= q/(alphaG[c]*V[c]);
        }
        seconds_.exchange += omp_get_wtime() - t0;
    }

    void collide(const double dt)
    {
        const double t0 = omp_get_wtime();
        const long n = long(x_.size());
        resizeScratch();
        loadHot();
        now_ = 0;
        if (rebuildAll_)
        {
            fullRebuild();
            rebuildAll_ = false;
        }
        for (long i = nListed_; i < n; ++i)
        {
            counter_[i] = 0;
            queue_[i] = -1;
            node_[i].bucket = -1;
            nbr_[i].clear();
            makeNeighbourList(i);
        }
        nListed_ = n;

        dtStep_ = dt;
        long queued = 0;
        #pragma omp parallel for schedule(dynamic, 1024) reduction(+:queued)
        for (long i = 0; i < n; ++i)
        {
            queue_[i] = -1;
            crossings_[i] = 0;
            if (dead_[i])
            {
                evType_[i] = -1;
                continue;
            }
            findEvents(i);
            if (evT_[i] < dt) ++queued;
        }
        const double t1 = omp_get_wtime();
        seconds_.predict += t1 - t0;

        nBlocks_ = int(std::max(1L, std::min(queued/200, 1L << 22)));
        blockWidth_ = dt/nBlocks_;
        blockHead_.assign(nBlocks_, -1);
        curBlock_ = 0;
        refTime_ = 0;
        heap_.clear();
        for (long i = 0; i < n; ++i)
        {
            if (!dead_[i]) queueAdd(int(i));
        }
        long events = 0;
        for (int i = queuePop(); i >= 0; i = queuePop())
        {
            ++events;
            now_ = evT_[i];
            const int type = evType_[i];
            if (type == 0) collisionEvent(i);
            else if (type == 2) faceEvent(i);
            else
            {
                update(i);
                makeNeighbourList(i);
                findEvents(i);
                queueAdd(i);
            }
        }
        counters_.events += events;
        const double t2 = omp_get_wtime();
        seconds_.events += t2 - t1;

        storeHot(dt);
        now_ = 0;
        seconds_.collide += omp_get_wtime() - t0;
    }

    void inject(const double dt, const volVectorField& U)
    {
        const double t0 = omp_get_wtime();
        const polyPatch& pp = mesh_.boundaryMesh()[inletPatch_];
        const vectorField& Ub = U.boundaryField()[inletPatch_];
        const vectorField& Sf = mesh_.Sf().boundaryField()[inletPatch_];
        const pointField& pts = mesh_.points();
        const faceList& faces = mesh_.faces();
        const vectorField& Cf = mesh_.faceCentres();
        long added = 0;
        forAll(pp, k)
        {
            const double rate = solidFraction_*rhoS_*std::max(-(Ub[k] & Sf[k]), 0.0);
            const double available = residual_[k] + rate*dt;
            const long cnt = long(std::floor(available/parcelMass_));
            residual_[k] = available - cnt*parcelMass_;
            if (!cnt) continue;
            const label f = pp.start() + k;
            const face& fc = faces[f];
            const point& c0 = Cf[f];
            std::vector<double> area(fc.size());
            double total = 0;
            forAll(fc, a)
            {
                area[a] = mag((pts[fc[a]] - c0) ^ (pts[fc.nextLabel(a)] - c0))*0.5;
                total += area[a];
            }
            const label owner = mesh_.faceOwner()[f];
            const point& cc = mesh_.cellCentres()[owner];
            for (long q = 0; q < cnt; ++q)
            {
                double pick = hsRng::uniform(injectRng_)*total;
                label tri = 0;
                while (tri < fc.size() - 1 && pick > area[tri])
                {
                    pick -= area[tri];
                    ++tri;
                }
                double s = hsRng::uniform(injectRng_), t = hsRng::uniform(injectRng_);
                if (s + t > 1)
                {
                    s = 1 - s;
                    t = 1 - t;
                }
                point p = c0 + s*(pts[fc[tri]] - c0) + t*(pts[fc.nextLabel(tri)] - c0);
                p += 1e-6*(cc - p);
                const double d = sampleDiameter(hsRng::uniform(injectRng_));
                push(p.x(), p.y(), p.z(), Ub[k].x(), Ub[k].y(), Ub[k].z(), d, parcelMass_, owner,
                     hsRng::next(injectRng_));
                ++added;
            }
        }
        counters_.injected += added;
        if (added) resizeScratch();
        seconds_.inject += omp_get_wtime() - t0;
    }

    void resetCounters()
    {
        counters_ = StepCounters();
    }

    void particleTotals(double& mass, vector& mom, double& ke) const
    {
        const long n = long(x_.size());
        double m = 0, px = 0, py = 0, pz = 0, k = 0;
        #pragma omp parallel for reduction(+:m, px, py, pz, k) schedule(static)
        for (long i = 0; i < n; ++i)
        {
            m += m_[i];
            px += m_[i]*ux_[i];
            py += m_[i]*uy_[i];
            pz += m_[i]*uz_[i];
            k += 0.5*m_[i]*(ux_[i]*ux_[i] + uy_[i]*uy_[i] + uz_[i]*uz_[i]);
        }
        mass = m;
        mom = vector(px, py, pz);
        ke = k;
    }

    void sortByCell()
    {
        const long n = long(x_.size());
        std::vector<long> order(n);
        for (long i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](long a, long b)
        {
            return dead_[a] != dead_[b] ? dead_[a] < dead_[b] : cell_[a] < cell_[b];
        });
        auto perm = [&](auto& v)
        {
            auto w = v;
            #pragma omp parallel for schedule(static)
            for (long i = 0; i < n; ++i) w[i] = v[order[i]];
            v.swap(w);
        };
        perm(x_); perm(y_); perm(z_); perm(ux_); perm(uy_); perm(uz_);
        perm(d_); perm(m_); perm(dc_); perm(ex_); perm(ey_); perm(ez_);
        perm(clock_); perm(cell_); perm(rng_);
        const long live = n - nDead_;
        auto cut = [&](auto& v) { v.resize(live); };
        cut(x_); cut(y_); cut(z_); cut(ux_); cut(uy_); cut(uz_);
        cut(d_); cut(m_); cut(dc_); cut(ex_); cut(ey_); cut(ez_);
        cut(clock_); cut(cell_); cut(rng_);
        dead_.assign(live, 0);
        nDead_ = 0;
        rebuildAll_ = true;
        resizeScratch();
    }
};

}

#endif

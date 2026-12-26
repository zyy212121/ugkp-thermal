#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <utility>
#include <limits>
#include <vector>
#include <random>
#include <numeric>
#include <array>
#include "PackingReception.H"
#include "GpuTaskDispatch.cuh"
#include "GpuParticleTasks.cuh"
#include "GpuPackingParcelKick.H"
#include "GpuParticleCellReduction.cuh"
#include "ParticleResidentInterval.H"
#include "ParticleBaseSlot.H"
namespace packingCg = cooperative_groups;
using GpuReal = std::conditional_t<FP_BITS == 32, float, double>;
using GpuTime = double;
#define GPU_OPERATOR_REAL GpuReal
#define GPU_OPERATOR_THERMAL 1
constexpr int packingBedThreads = 256, N = 1032, C = 4, F = 8;
struct DeviceState
{
    ugkp::PackingReception reception;
    int multiprocessorCount = 1, packingTaskFlag[F];
    alignas(8) PackingTileTask packingTasks[F];
    alignas(8) GpuReal packingSectionMass[F * packingSectionNodes];
    unsigned char *compactPStatus = nullptr;
    int *particleSlotScratch;
    ugkwp::ParticleResidentInterval particleResidentInterval{};
    unsigned long long rngSeed = 733, pOrigId[N];
    double rhoSolid = 1, packingFraction = .63, V[C];
    int cellPlaneStart[C], cellPlaneCount[C], cellFaceNeighbor[F], pCellId[N], pStatus[N], pStuck[N], nCells,
        particleCapacity, *particleCountDevice;
    double planeNx[F], planeNy[F], planeNz[F], planeD[F], cellLength[C], px[N], py[N], pz[N];
    GpuReal pux[N], puy[N], puz[N], puxOld[N], puyOld[N], puzOld[N], pm[N], pTheta[N];
    PackingParcelKick<GpuReal> packingParcelKicks[N];
};
struct World
{
    DeviceState s;
    ugkp::PackingBedCell beds[C];
    int slots[N];
    int n, active, arrivals[C], end[C], queue[2 * C + 1], next[N], crossings[N + 1], bucket[N + 1];
    unsigned long long credit[std::max(C, ugkp::PackingReception::selectBins)];
    double remaining[N], support[C * 3], mass[C];
};
template <class T> __device__ T clampRange(T x, T a, T b)
{
    return x < a ? a : x > b ? b : x;
}
template <class T> __device__ T clampMin(T x, T a)
{
    return x < a ? a : x;
}
struct ParticleFlightVector
{
    GpuReal x, y, z;
};
__device__ ParticleFlightVector particleFlightShift(const DeviceState &, int)
{
    return {};
}
#include "GpuFaceGeometry.cuh"
#include "JointPressureKernels.cuh"
void checkCuda(cudaError_t error)
{
    if (error != cudaSuccess)
    {
        fprintf(stderr, "%s\n", cudaGetErrorString(error));
        exit(2);
    }
}
__global__ void initialize(World *w, int count)
{
    auto &s = w->s;
    auto &r = s.reception;
    if (!threadIdx.x)
    {
        s.particleSlotScratch = w->slots;
        r.bed = w->beds;
        r.bedActive = &w->active;
        r.bucket = w->bucket;
        r.arrivals = w->arrivals;
        r.bucketEnd = w->end;
        r.bedRemaining = w->remaining;
        r.queue = w->queue;
        r.next = w->next;
        r.crossings = w->crossings;
        r.bedWallImpulse = w->support;
        r.mass = w->mass;
        r.credit = w->credit;
        s.particleCountDevice = &w->n;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x)
    {
        const auto k = s.packingParcelKicks[i];
        if (k.dy == 0)
        {
            const int c = s.pCellId[i], plane = s.cellPlaneStart[c];
            const bool local = s.pux[i] * s.planeNx[plane] < s.planeD[plane];
            const bool partial = !local && (s.pux[i] + k.dx) * s.planeNx[plane] > s.planeD[plane];
            r.bucket[1 + atomicAdd(r.bedActive, 1)] = partial ? ~i : i;
            r.crossings[1 + i] = local ? ~plane : plane;
            r.bedRemaining[i] = fabs(double(k.dx));
            atomicAdd(&r.bed[local ? c : s.cellFaceNeighbor[plane]].incoming, double(s.pm[i]));
        }
        else
            queueJointPackingPressure(s, i, s.pCellId[i], 1., GpuReal(1));
    }
}
constexpr double sq = .7071067811865475244;
using V = std::array<double, 3>;
V operator+(V a, V b)
{
    for (int k = 0; k < 3; ++k)
        a[k] += b[k];
    return a;
}
V operator-(V a, V b)
{
    for (int k = 0; k < 3; ++k)
        a[k] -= b[k];
    return a;
}
V operator*(double b, V a)
{
    for (int k = 0; k < 3; ++k)
        a[k] *= b;
    return a;
}
double dot(V a, V b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
double norm(V a)
{
    return sqrt(dot(a, a));
}
V vel(const DeviceState &s, int i)
{
    return {s.pux[i], s.puy[i], s.puz[i]};
}
V kick(const DeviceState &s, int i)
{
    auto j = s.packingParcelKicks[i];
    return {j.dx, j.dy, j.dz};
}
V normal(const DeviceState &s, int p)
{
    return {s.planeNx[p], s.planeNy[p], s.planeNz[p]};
}
void add(World &w, int c, double m, V v, bool fixed = false)
{
    const int i = w.n++;
    auto &s = w.s;
    s.pCellId[i] = c;
    s.pm[i] = m;
    s.puxOld[i] = s.pux[i] = v[0];
    s.puyOld[i] = s.puy[i] = v[1];
    s.puzOld[i] = s.puz[i] = v[2];
    s.pStatus[i] = 1;
    s.pStuck[i] = fixed;
}
enum
{
    SYMM,
    MIXED,
    LOCAL,
    FIXED,
    OBLIQUE,
    TWOBEDS,
    REPEATED,
    CONTACTS,
    ALLLOCAL,
    CASCADE,
    COMBINED,
    PRIOR,
    PARTIAL,
    ONESIDE,
    INDEPENDENT,
    SPARSE,
    ISOLATED
};
const char *names[] = {"equal",     "mixed",    "localPeer", "fixed",    "oblique", "multiPeer", "repeat",
                       "twoGroups", "allLocal", "cascade",   "combined", "prior",   "partial",   "oneSide",
                       "independent", "sparse", "isolated"};
void setup(World &w, int mode, int n, const std::vector<int> &id)
{
    auto &s = w.s;
    s.nCells = 4;
    s.particleCapacity = N;
    const bool allLocal = mode == ALLLOCAL || mode == ONESIDE, local = mode == LOCAL || allLocal;
    const bool opposite = mode == PRIOR || mode == PARTIAL;
    int idx = 0;
    for (int g = 0; g < 1 + (mode == CONTACTS || mode == CASCADE || opposite); ++g)
    {
        int c = mode == CONTACTS ? g * 2 : g;
        s.cellLength[c] = 1;
        s.cellPlaneStart[c] = idx;
        auto face = [&](V v, double d, int peer)
        {
            s.planeNx[idx] = v[0];
            s.planeNy[idx] = v[1];
            s.planeNz[idx] = v[2];
            s.planeD[idx] = d;
            s.cellFaceNeighbor[idx++] = peer;
            s.cellPlaneCount[c]++;
        };
        if (opposite && c)
            face({-1, 0, 0}, .60, 0);
        else if (mode == CASCADE && c)
        {
            face({1, 0, 0}, .16, c + 1);
            face({0, 1, 0}, .19, c + 1);
        }
        else
        {
            face({1, 0, 0}, .60, c + 1);
            face({0, 1, 0}, local ? .40 : .59, mode == TWOBEDS ? 2 : c + 1);
        }
        if (mode == REPEATED)
            face({1, 0, 0}, .60, c + 1);
        if (mode == OBLIQUE)
            face({-sq, sq, 0}, .058, -1);
    }
    for (int i = 0; i < n; i++)
    {
        int j = id[i], c = mode == CONTACTS ? (j % 2) * 2 : 0;
        s.pOrigId[i] = j + 1;
        bool equal = mode == SYMM;
        double m = equal ? 1 : .92 + (j * 791 % 37) / 128.;
        double x = allLocal ? .1 : equal ? 1 : 1 + (j * 927 % 17) / 180., y = local ? .12 : .91;
        if (mode == CASCADE && j % 2)
        {
            add(w, 1, m, {.3, .31, .01});
            s.packingParcelKicks[i] = {i, GpuReal(-.28), GpuReal(-.3), 0};
            continue;
        }
        if (opposite && j % 3 == 1)
        {
            add(w, 1, m, {-.7, 0., 0.});
            s.packingParcelKicks[i] = {i, GpuReal(mode == PARTIAL ? .05 : .35), 0, 0};
            continue;
        }
        add(w, c, m, {x, y, .01});
        const double dx = equal ? -1. : (allLocal ? .8 : -.96);
        const double dy = equal ? -.91 : (local ? .77 : -.87);
        const bool oneFace = mode == ONESIDE || mode == INDEPENDENT || (mode == COMBINED && j % 3) ||
                             (mode == SPARSE && j % 16) || (mode == ISOLATED && j != 0);
        s.packingParcelKicks[i] = {i, GpuReal(dx), GpuReal(oneFace ? 0. : dy), 0};
    }
    if (local)
        add(w, 0, n * 1.2, {1.2, 1.28, 0});
    if (!allLocal)
        add(w, 1, n * .42, {0, mode == OBLIQUE ? .80 : 0, 0});
    if (mode == MIXED || mode == LOCAL || mode == OBLIQUE)
        add(w, 1, n * .18, {}, true);
    if (mode == LOCAL || mode == ALLLOCAL)
        add(w, 0, n * .38, {}, true);
    if (mode == FIXED)
    {
        w.n = n;
        add(w, 1, n * .55, {}, true);
    }
    if (mode == TWOBEDS || mode == CASCADE)
        add(w, 2, n * .55, {0, 0, 0});
    if (mode == CONTACTS)
        add(w, 3, n * .36, {0, 0, 0});
}
struct Metrics
{
    double maxP = 0, maxE = 0, minTheta = 0, minLoss = 1e20, maxSym = 0, maxPerm = 0, maxThermal = 0, maxCap = 0;
    int tests = 0, unpaid = 0, active = 0, bad = 0, all = 0;
};
void record(const World &in, const World &out, const std::vector<int> &id, int mode, Metrics &z,
            std::vector<V> &vref, std::vector<double> &qref, bool first)
{
    auto &a = in.s;
    auto &b = out.s;
    int n = id.size();
    V dp = {};
    double e = 0, e0 = 0, p0 = 0, de = 0;
    z.tests++;
    z.all += n;
    if (out.active != n)
        z.bad++;
    std::vector<bool> seen(n);
    for (int c = 0; c < a.nCells; c++)
        dp = dp + V{out.support[3 * c], out.support[3 * c + 1], out.support[3 * c + 2]};
    for (int i = 0; i < in.n; i++)
    {
        const auto u = vel(a, i), v = vel(b, i);
        double m = a.pm[i], th = b.pTheta[i];
        if (!std::isfinite(th + norm(v)) || a.pm[i] != b.pm[i] || b.pux[i] != b.puxOld[i] ||
            b.puy[i] != b.puyOld[i] || b.puz[i] != b.puzOld[i])
            z.bad++;
        e0 += .5 * m * dot(u, u);
        p0 += m * norm(u);
        dp = dp + m * (v - u);
        de += 1.5 * m * th;
        e += m * (.5 * (dot(v, v) - dot(u, u)) + 1.5 * th);
        z.minTheta = std::min(z.minTheta, th);
        if (i >= n)
            continue;
        if (first)
        {
            vref[id[i]] = v;
            qref[id[i]] = th;
        }
        z.maxPerm = std::max(z.maxPerm, norm(vref[id[i]] - v));
        z.maxThermal = std::max(z.maxThermal, std::abs(qref[id[i]] - th));
        if (mode == SYMM)
        {
            z.maxSym = std::max(z.maxSym, norm(vel(b, 0) - v));
            const auto bed = vel(b, n);
            z.maxSym = std::max(z.maxSym, std::hypot(bed[0] - v[0], bed[1] - v[1]));
            if (v[2] != u[2] || bed[2] != 0)
                z.bad++;
        }
        const int parcel = out.bucket[i + 1];
        if (parcel < 0 || parcel >= n || seen[parcel])
            z.bad++;
        else
            seen[parcel] = true;
        z.active += out.next[i] == ugkp::PackingReception::retrace;
        const int c = a.pCellId[i];
        for (int f = a.cellPlaneStart[c]; f < a.cellPlaneStart[c] + a.cellPlaneCount[c]; ++f)
        {
            auto normal0 = normal(a, f);
            double tol = a.planeD[f] + 1e-9;
            bool free = dot(u, normal0) > tol, trial = dot(u + kick(a, i), normal0) > tol,
                 last = dot(v, normal0) > tol;
            if (free == trial && free != last)
            {
                z.unpaid++;
            }
            if (free != trial || (mode == PARTIAL && c == 1))
            {
                double sign = free ? 1 : -1;
                z.maxCap = std::max(z.maxCap, sign * dot(u - v + kick(a, i), normal0));
            }
        }
    }
    if (!std::isfinite(norm(dp) + e))
        z.bad++;
    z.maxP = std::max(z.maxP, norm(dp) / p0);
    z.maxE = std::max(z.maxE, std::abs(e) / e0);
    z.minLoss = std::min(z.minLoss, de / e0);
}
__global__ void offerToOneReceiver(World *w, int n)
{
    const int lane = threadIdx.x;
    auto &s = w->s;
    auto &r = s.reception;
    if (!lane)
    {
        s.V[0] = 2. * n;
        s.V[1] = n;
        r.mass[0] = 0;
        r.mass[1] = n + double(s.pm[n]);
        r.queue[0] = 1;
        r.queue[1] = 1;
        r.largestReceiver = n;
        r.crossings[0] = n;
    }
    if (lane < C)
    {
        r.arrivals[lane] = r.bucketEnd[lane] = lane == 1 ? n : 0;
        r.queue[C + 1 + lane] = lane == 1;
        r.credit[lane] = 0;
    }
    for (int i = lane; i < n; i += blockDim.x)
    {
        r.next[i] = 1;
        r.crossings[1 + i] = i;
    }
}

void checkAdmission(World *dev, World &state, const std::vector<int> &id, std::vector<int> &reference, bool first,
                    Metrics &z)
{
    const int n = id.size();
    offerToOneReceiver<<<1, 256>>>(dev, n);
    auto *s = &dev->s;
    bucketPackingArrivals<<<2, 256>>>(s);
    void *args[] = {&s};
    checkCuda(
        cudaLaunchCooperativeKernel(reinterpret_cast<void *>(resolvePackingReceivers), dim3(2), dim3(256), args));
    checkCuda(cudaMemcpy(&state, dev, sizeof(state), cudaMemcpyDeviceToHost));
    int accepted = 0;
    for (int i = 0; i < n; i++)
    {
        const int result = state.next[i];
        if (first)
            reference[id[i]] = result;
        if (result != reference[id[i]] || (result != 1 && result != ugkp::PackingReception::denied))
            z.bad++;
        accepted += result == 1;
    }
    const double finalMass = accepted + double(state.s.pm[n]);
    const double debitedMass = (n + double(state.s.pm[n])) - (n - accepted);
    if (finalMass > .63 * n || finalMass + 1 <= .63 * n || state.mass[1] != debitedMass ||
        state.mass[0] != n - accepted)
        z.bad++;
}

void settleRejected(World *dev, World &w, int blocks = 4)
{
    checkCuda(cudaMemcpy(dev, &w, sizeof(w), cudaMemcpyHostToDevice));
    initialize<<<1, 256>>>(dev, 0);
    measurePackingBedKernel<<<2, 256>>>(&dev->s);
    double dt = 1.;
    auto sp = &dev->s;
    void *args[] = {&sp, &dt};
    checkCuda(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(solvePackingBedKernel<false>),
                                          dim3(blocks), dim3(256), args));
    applyPackingBedKernel<false><<<2, 256>>>(&dev->s);
    clearPackingBedKernel<<<1, 32>>>(&dev->s);
    checkCuda(cudaMemcpy(&w, dev, sizeof(w), cudaMemcpyDeviceToHost));
}

bool checkRejectedChain(World *dev, int n, bool fixed, bool split = false)
{
    World w{};
    auto &s = w.s;
    s.nCells = split ? 4 : 3;
    s.particleCapacity = N;
    for (int c = 0; c < 2; c++)
    {
        s.cellFaceNeighbor[c] = c + 1;
        s.planeNx[c] = 1;
        for (int j = 0; j < n; j++)
        {
            const int i = w.n;
            add(w, c, .75, {c ? 1. : .75, 0, 0});
            s.puxOld[i] += .125;
            w.bucket[++w.active] = i;
            w.next[i] = c;
            w.beds[c + 1].incoming += s.pm[i];
        }
    }
    add(w, 2, n * .75, {}, fixed);
    if (split)
    {
        const int i = w.n;
        add(w, 0, 1, {});
        add(w, 3, 1, {});
        s.cellFaceNeighbor[2] = 3;
        s.planeNx[2] = 1;
        w.bucket[++w.active] = i;
        w.next[i] = 2;
        w.beds[3].incoming = 1;
    }
    settleRejected(dev, w, split ? 2 : 4);
    double a = .75, b = 1, c = 0;
    for (int step = 0; step < 16; step++)
    {
        const double ab = .5 * std::max(0., a - b);
        const double bc = (fixed ? 1. : .5) * std::max(0., b - c);
        a -= ab;
        b += ab - bc;
        if (!fixed) c += bc;
    }
    double p = w.support[6], e = 0, error = 0;
    for (int i = 0; i < w.n; i++)
    {
        const double u = s.pux[i], ref = i < n ? a : i < 2 * n ? b : i == 2 * n ? c : 0.;
        if (!std::isfinite(u + s.puxOld[i] + s.pTheta[i]) || s.pTheta[i] < 0) return false;
        error = std::max(error, std::abs(u - ref));
        error = std::max(error, std::abs(s.puxOld[i] - ref - (i < 2 * n ? .125 : 0.)));
        p += s.pm[i] * u;
        e += s.pm[i] * (.5 * u * u + 1.5 * s.pTheta[i]);
    }
    const double dp = std::abs(p / (.75 * n) - 1.75), de = std::abs(e / (.75 * n) - .78125);
    const double tol = FP_BITS == 32 ? 2e-6 : 1e-12;
    printf("rejected chain n=%d fixed=%d velocity=%.3g momentum=%.3g energy=%.3g\n", n, fixed, error, dp, de);
    return error < tol && dp < tol && de < tol;
}

bool checkOpposingPair(World *dev, int n, double ratio)
{
    World w{};
    auto &s = w.s;
    s.nCells = 4;
    s.particleCapacity = N;
    for (int c = 0; c < 3; ++c)
    {
        const int target = c == 1 ? 0 : c + 1;
        s.cellFaceNeighbor[c] = target;
        s.planeNx[c] = c == 1 ? -1 : 1;
        for (int j = 0; j < n; ++j)
        {
            const int i = w.n;
            add(w, c, c == 1 ? ratio : 1., {s.planeNx[c], 0, 0});
            w.bucket[++w.active] = i;
            w.next[i] = c;
            w.beds[target].incoming += s.pm[i];
        }
    }
    add(w, 3, n, {});
    if (n > 1) std::shuffle(w.bucket + 1, w.bucket + 1 + w.active, std::mt19937(42));
    settleRejected(dev, w, n > 1 ? 2 : 4);
    double error = 0, energy[2] = {}, momentum[2] = {};
    for (int i = 0; i < w.n; ++i)
    {
        const bool independent = i >= 2 * n;
        const double ref = independent ? .5 : (1 - ratio) / (1 + ratio);
        const double u = s.pux[i];
        if (!std::isfinite(u + s.pTheta[i]) || u != s.puxOld[i] || s.pTheta[i] < 0) return false;
        error = std::max(error, std::abs(u - ref));
        momentum[independent] += s.pm[i] * u;
        energy[independent] += s.pm[i] * (.5 * u * u + 1.5 * s.pTheta[i]);
    }
    const double dp = std::max(std::abs(momentum[0] / n - (1 - ratio)), std::abs(momentum[1] / n - 1));
    const double de = std::max(std::abs(energy[0] / n - .5 * (1 + ratio)), std::abs(energy[1] / n - .5));
    const double tol = FP_BITS == 32 ? 2e-6 : 1e-12;
    printf("opposing + independent n=%d ratio=%.1f velocity=%.3g momentum=%.3g energy=%.3g\n", n, ratio, error, dp, de);
    return error < tol && dp < tol && de < tol;
}

bool checkRejectionOrder(World *dev)
{
    World w{};
    auto &s = w.s;
    s.nCells = 4;
    s.particleCapacity = N;
    const double grazing = 64 * std::numeric_limits<GpuReal>::epsilon();
    for (int c = 0; c < 3; ++c)
    {
        const int target = c == 1 ? 0 : c + 1;
        s.cellFaceNeighbor[c] = target;
        s.planeNx[c] = c == 1 ? -1 : 1;
        for (int j = 0; j < 257; ++j)
        {
            const int i = w.n;
            const double mass = 1 + j % 3;
            const V v = c == 2 ? V{grazing, 1000, 0} : V{s.planeNx[c] * (1 + (j % 7) * .125), 0, 0};
            add(w, c, mass, v);
            w.bucket[++w.active] = i;
            w.next[i] = c;
            w.beds[target].incoming += mass;
        }
    }
    add(w, 3, 512., {});
    const auto input = w;
    settleRejected(dev, w, 4);
    double error = 0;
    for (int blocks : {1, 2, 4})
    {
        auto test = input;
        auto &out = test.s;
        std::shuffle(test.bucket + 1, test.bucket + 1 + test.active, std::mt19937(37 + blocks));
        const auto order = test;
        settleRejected(dev, test, blocks);
        for (int i = 0; i < w.n; ++i)
        {
            if (!std::isfinite(out.pux[i] + out.pTheta[i]) || out.pTheta[i] < 0) return false;
            if (i < w.active && (test.bucket[i + 1] != order.bucket[i + 1] || test.next[i] != input.next[i]))
                return false;
            if (out.pCellId[i] == 2 && (out.pux[i] != grazing || out.puy[i] != 1000 || out.pTheta[i] != 0))
                return false;
            error = std::max(error, std::abs(double(out.pux[i] - s.pux[i])));
            error = std::max(error, std::abs(double(out.pTheta[i] - s.pTheta[i])));
        }
    }
    printf("rejection shuffled + grazing n=%d velocity/theta=%.3g\n", w.active, error);
    return error < (FP_BITS == 32 ? 2e-6 : 1e-12);
}

int main()
{
    World *dev = nullptr;
    checkCuda(cudaMalloc(&dev, sizeof(World)));
    std::mt19937 rng(733);
    bool failed = false;
    for (int mode = 0; mode <= ISOLATED; mode++)
    {
        Metrics z{};
        for (int n : {1, 2, 3, 7, 17, 31, 32, 33, 65, 129, 255, 256, 257, 481, 735, 1025})
        {
            std::vector<int> id(n);
            std::iota(id.begin(), id.end(), 0);
            std::vector<int> admission(n);
            std::vector<V> v(n);
            std::vector<double> th(n);
            for (int t = 0; t < 5; t++)
            {
                if (t)
                    std::shuffle(id.begin(), id.end(), rng);
                World input{}, out{};
                setup(input, mode, n, id);
                checkCuda(cudaMemcpy(dev, &input, sizeof(input), cudaMemcpyHostToDevice));
                initialize<<<1, 256>>>(dev, n);
                measurePackingBedKernel<<<2, 256>>>(&dev->s);
                double dt = 1.;
                auto sp = &dev->s;
                void *args[] = {&sp, &dt};
                checkCuda(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(solvePackingBedKernel<true>),
                                                      dim3(t == 0 ? (n + 255) / 256 : (t % 2 == 0 ? 1 : 2)),
                                                      dim3(256), args));
                applyPackingBedKernel<true><<<2, 256>>>(&dev->s);
                clearPackingBedKernel<<<1, 32>>>(&dev->s);
                checkCuda(cudaMemcpy(&out, dev, sizeof(out), cudaMemcpyDeviceToHost));
                record(input, out, id, mode, z, v, th, !t);
                if (mode == SYMM)
                    checkAdmission(dev, out, id, admission, !t, z);
            }
        }
        printf("%-11s %d cases n=%d active=%d p=%.3g e=%.3g loss_min=%.3g theta_min=%.3g cap=%.3g unpaid=%d "
               "spread=%.3g reorder_v=%.3g reorder_theta=%.3g invalid=%d\n",
               names[mode], z.tests, z.all, z.active, z.maxP, z.maxE, z.minLoss, z.minTheta, z.maxCap, z.unpaid,
               z.maxSym, z.maxPerm, z.maxThermal, z.bad);
        double tol = FP_BITS == 32 ? 1e-6 : 1e-12;
        failed |= z.bad || z.maxP > tol || z.maxE > tol || z.minTheta < -tol || z.unpaid || z.maxCap > tol ||
                  z.maxSym > tol || z.maxPerm > tol || z.maxThermal > tol || z.active != z.all;
    }
    for (int n : {1, 257})
        for (bool fixed : {false, true})
            failed |= !checkRejectedChain(dev, n, fixed);
    for (int n : {128, 256})
        for (bool fixed : {false, true})
            failed |= !checkRejectedChain(dev, n, fixed, true);
    for (int n : {1, 257})
        for (double ratio : {1., 3.})
            failed |= !checkOpposingPair(dev, n, ratio);
    failed |= !checkRejectionOrder(dev);
    checkCuda(cudaFree(dev));
    return failed ? 1 : 0;
}

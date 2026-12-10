#pragma once
#include <cstddef>
#include <type_traits>
#include "gasWall/WallFamily.H"
#include "ParticleSeenGas.cuh"

constexpr int particleNearWallFaceValues = 7;


__device__ __forceinline__ ParticleSeenGas particlePrimitiveGas(const DeviceState& s, const int c)
{
    const GpuReal snapshot = clampMin(finiteOr(s.Tgas[c], s.TgasMin), s.TgasMin);
    return
    {
        GpuReal(clampRange(finiteOr(snapshot, s.TgasMin), s.TgasMin, GPU_R(1e30f))),
        GpuReal(finiteOr(s.Ux[c], GPU_OPERATOR_R(0.0))),
        GpuReal(finiteOr(s.Uy[c], GPU_OPERATOR_R(0.0))),
        GpuReal(finiteOr(s.Uz[c], GPU_OPERATOR_R(0.0)))
    };
}

struct ParticleGasWallHit
{
    int face;
    int plane;
    GpuReal height;
};

struct ParticleGasVector
{
    GpuReal x, y, z;
};

__device__ __forceinline__ ParticleGasWallHit nearestParticleGasWall(const DeviceState& s, const int i, const int c)
{
    ParticleGasWallHit best{-1, -1, GpuReal(0)};
    const GPU_OPERATOR_GEOMETRY x = s.px[i];
    const GPU_OPERATOR_GEOMETRY y = s.py[i];
    const GPU_OPERATOR_GEOMETRY z = s.pz[i];
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    for (int k = 0; k < count; ++k)
    {
        const int plane = start + k;
        const int f = s.cellFaceId[plane];
        if (f < s.nInternalFaces || f >= s.nFaces || s.riemannBoundaryKind[f] != 2) continue;
        const GpuReal gap = fmax(-GpuReal(facePlaneDistance(s, plane, x, y, z)), GpuReal(0));
        if (best.face < 0 || gap < best.height) best = {f, plane, gap};
    }
    if (best.face >= 0)
        best.height += GpuReal(0.5)*GpuReal(clampMin(finiteOr(s.pd[i], s.particleDiameterFallback), GPU_R(1e-12f)));
    return best;
}

__device__ __forceinline__ const GpuReal* particleNearWallFaceProfile(const DeviceState& s, const ParticleGasWallHit& hit)
{
    return s.particleNearWallFace + std::size_t(hit.face - s.nInternalFaces)*particleNearWallFaceValues;
}

__device__ __forceinline__ GpuReal particleNearWallMomentumFraction(const DeviceState& s, const ParticleGasWallHit& hit)
{
    if (hit.face < 0) return GpuReal(1);
    const GpuReal* face = particleNearWallFaceProfile(s, hit);
    if (!(face[2] >= GpuReal(0))) return GpuReal(1);
    return fmin(face[2]*hit.height, GpuReal(1));
}

template<bool Drag>
__device__ __forceinline__ ParticleSeenGas particleSublayerGas
(
    const GpuReal* face, const GpuReal height, ParticleSeenGas gas
)
{
    if (!(face[2] >= GpuReal(0))) return gas;
    const GpuReal span = gas.T - face[0];
    const GpuReal thermal = span != GpuReal(0)
      ? clampRange(face[1]*height/span, GpuReal(0), GpuReal(1)) : GpuReal(1);
    const GpuReal rise=face[1]*height;
    gas.T=rise>GpuReal(0) && span<=GpuReal(0)
        ? face[0]+fmin(rise,face[6]) : face[0]+thermal*span;
    if constexpr (Drag)
    {
        const GpuReal momentum = fmin(face[2]*height, GpuReal(1));
        gas.ux = face[3] + momentum*(gas.ux - face[3]);
        gas.uy = face[4] + momentum*(gas.uy - face[4]);
        gas.uz = face[5] + momentum*(gas.uz - face[5]);
    }
    return gas;
}

struct ParticleWallSublayerGas
{
    template<bool Drag>
    __device__ static ParticleSeenGas seenAt
    (
        const DeviceState& s, const int, const int, const ParticleSeenGas& gas, const ParticleGasWallHit& hit
    )
    {
        if (hit.face < 0) return gas;
        return particleSublayerGas<Drag>(particleNearWallFaceProfile(s, hit), hit.height, gas);
    }

    template<bool Drag>
    __device__ static ParticleSeenGas seen(const DeviceState& s, const int i, const int c, const ParticleSeenGas& gas)
    {
        return seenAt<Drag>(s, i, c, gas, nearestParticleGasWall(s, i, c));
    }
};

struct ParticleWallLayerProfileGas
{
    template<bool Drag>
    __device__ static ParticleSeenGas seenAt
    (
        const DeviceState& s, const int, const int, const ParticleSeenGas& gas, const ParticleGasWallHit& hit
    )
    {
        if (hit.face < 0) return gas;
        const GpuReal* fallback = particleNearWallFaceProfile(s, hit);
        const auto& layer = s.gasBoundaryLayer;
        const auto& model = s.gasBoundaryLayerModel;
        const int slot = layer.faceSlot ? layer.faceSlot[hit.face] : -1;
        if (slot < 0 || slot >= layer.count) return particleSublayerGas<Drag>(fallback, hit.height, gas);
        const auto& frame = model.acceptedFrame[slot];
        const int nodes = frame.nodes;
        const GpuReal distance = GpuReal(frame.distance);
        const GpuReal stretch = GpuReal(frame.stretch);
        if (!frame.valid || nodes < 2 || !(distance > GpuReal(0)) || !(stretch > GpuReal(0)))
            return particleSublayerGas<Drag>(fallback, hit.height, gas);
        if (hit.height >= distance) return gas;
        constexpr int B = ugkwp::compiledGasSpecies + 4;
        const GpuReal intervals = GpuReal(nodes - 1);
        const int k = min(int(pow(hit.height/distance, GpuReal(1)/stretch)*intervals), nodes - 2);
        const GpuReal y0 = distance*pow(GpuReal(k)/intervals, stretch);
        const GpuReal y1 = distance*pow(GpuReal(k + 1)/intervals, stretch);
        const GpuReal w = y1 > y0 ? clampRange((hit.height - y0)/(y1 - y0), GpuReal(0), GpuReal(1)) : GpuReal(0);
        const GpuReal* lower = model.acceptedHistory + (std::size_t(slot)*nodes + k)*B;
        const GpuReal* upper = lower + B;
        ParticleSeenGas seen = gas;
        seen.T = GpuReal(frame.temperature) + lower[2] + w*(upper[2] - lower[2]);
        if constexpr (Drag)
        {
            const GpuReal nx = GpuReal(frame.normal[0]), ny = GpuReal(frame.normal[1]), nz = GpuReal(frame.normal[2]);
            const GpuReal wallN=fallback[3]*nx+fallback[4]*ny+fallback[5]*nz;
            const GpuReal normal = wallN+(gas.ux*nx + gas.uy*ny + gas.uz*nz-wallN)
               *fmin(GpuReal(s.deltaCoeffs[hit.face])*hit.height, GpuReal(1));
            seen.ux = normal*nx;
            seen.uy = normal*ny;
            seen.uz = normal*nz;
            for (int a = 0; a < 2; ++a)
            {
                const GpuReal tangential = lower[a] + w*(upper[a] - lower[a]) + GpuReal(frame.wallU[a]);
                seen.ux += tangential*GpuReal(frame.tangent[a][0]);
                seen.uy += tangential*GpuReal(frame.tangent[a][1]);
                seen.uz += tangential*GpuReal(frame.tangent[a][2]);
            }
        }
        return seen;
    }

    template<bool Drag>
    __device__ static ParticleSeenGas seen(const DeviceState& s, const int i, const int c, const ParticleSeenGas& gas)
    {
        return seenAt<Drag>(s, i, c, gas, nearestParticleGasWall(s, i, c));
    }
};

__device__ __forceinline__ unsigned long long particleDispersionMix(unsigned long long z)
{
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27))*0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double particleDispersionUnit(const unsigned long long z)
{
    return (double((z >> 11) + 1ULL))*(1.0/9007199254740993.0);
}

struct ParticleEddyDispersion
{
    __device__ static ParticleSeenGas apply
    (
        const DeviceState& s, const int i, const int c, ParticleSeenGas gas, const ParticleGasWallHit& hit
    )
    {
        const double k = double(finiteOr(s.k[c], GPU_R(0.0)));
        const double omega = double(finiteOr(s.omega[c], GPU_R(0.0)));
        if (!(k > 0.0) || !(omega > 0.0)) return gas;
        const unsigned long long id = s.pOrigId[i] ^ particleDispersionMix(s.rngSeed);
        const double phase = particleDispersionUnit(particleDispersionMix(id ^ 0x6a09e667f3bcc909ULL));
        const unsigned long long eddy = static_cast<unsigned long long>(floor(s.particleEddyClock[i] + phase));
        const unsigned long long key = particleDispersionMix(id ^ particleDispersionMix(eddy));
        const double u1 = particleDispersionUnit(particleDispersionMix(key ^ 0x1ULL));
        const double u2 = particleDispersionUnit(particleDispersionMix(key ^ 0x2ULL));
        const double u3 = particleDispersionUnit(particleDispersionMix(key ^ 0x3ULL));
        const double u4 = particleDispersionUnit(particleDispersionMix(key ^ 0x4ULL));
        const double r1 = sqrt(-2.0*log(u1)), r2 = sqrt(-2.0*log(u3));
        const double twoPi = 6.283185307179586;
        const double sigma = sqrt(2.0*k/3.0)*double(particleNearWallMomentumFraction(s, hit));
        gas.ux += GpuReal(sigma*r1*cos(twoPi*u2));
        gas.uy += GpuReal(sigma*r1*sin(twoPi*u2));
        gas.uz += GpuReal(sigma*r2*cos(twoPi*u4));
        return gas;
    }
};

struct ParticleSaffmanMeiLift
{
    __device__ static ParticleGasVector vorticity
    (
        const DeviceState& s, const int c, const ParticleGasWallHit& hit
    )
    {
        if (hit.face >= 0)
        {
            const GpuReal* face = particleNearWallFaceProfile(s, hit);
            if (face[2] >= GpuReal(0) && face[2]*hit.height < GpuReal(1))
            {
                const ParticleSeenGas cell = particleCouplingGas(s, c);
                const GpuReal nx = GpuReal(s.planeNx[hit.plane]);
                const GpuReal ny = GpuReal(s.planeNy[hit.plane]);
                const GpuReal nz = GpuReal(s.planeNz[hit.plane]);
                const GpuReal dx = cell.ux - face[3], dy = cell.uy - face[4], dz = cell.uz - face[5];
                const GpuReal dn = dx*nx + dy*ny + dz*nz;
                const GpuReal sx = face[2]*(dx - dn*nx), sy = face[2]*(dy - dn*ny), sz = face[2]*(dz - dn*nz);
                return {-(ny*sz - nz*sy), -(nz*sx - nx*sz), -(nx*sy - ny*sx)};
            }
        }
        return
        {
            GpuReal(finiteOr(s.gradUzY[c], GPU_R(0.0)) - finiteOr(s.gradUyZ[c], GPU_R(0.0))),
            GpuReal(finiteOr(s.gradUxZ[c], GPU_R(0.0)) - finiteOr(s.gradUzX[c], GPU_R(0.0))),
            GpuReal(finiteOr(s.gradUyX[c], GPU_R(0.0)) - finiteOr(s.gradUxY[c], GPU_R(0.0)))
        };
    }

    __device__ static ParticleGasVector acceleration
    (
        const DeviceState& s, const int c, const ParticleSeenGas& gas, const ParticleGasWallHit& hit,
        const GpuReal ux, const GpuReal uy, const GpuReal uz,
        const GpuReal diameter, const GpuReal rho, const GpuReal mu
    )
    {
        const ParticleGasVector w = vorticity(s, c, hit);
        const GpuReal rx = gas.ux - ux, ry = gas.uy - uy, rz = gas.uz - uz;
        const GpuReal slip = sqrt(rx*rx + ry*ry + rz*rz);
        const GpuReal spin = sqrt(w.x*w.x + w.y*w.y + w.z*w.z);
        if (!(slip > GpuReal(0)) || !(spin > GpuReal(0)) || !(mu > GpuReal(0)) || !(rho > GpuReal(0)))
            return {GpuReal(0), GpuReal(0), GpuReal(0)};
        const GpuReal reP = rho*diameter*slip/mu;
        const GpuReal reG = rho*diameter*diameter*spin/mu;
        const GpuReal beta = GpuReal(0.5)*reG/reP;
        const GpuReal correction = reP <= GpuReal(40)
          ? (GpuReal(1) - GpuReal(0.3314)*sqrt(beta))*exp(-reP/GpuReal(10)) + GpuReal(0.3314)*sqrt(beta)
          : GpuReal(0.0524)*sqrt(beta*reP);
        const GpuReal scale = GpuReal(3.0844)*correction*sqrt(rho*mu/spin)
           /(GpuReal(s.rhoSolid)*diameter);
        const GpuReal ax = scale*(ry*w.z - rz*w.y);
        const GpuReal ay = scale*(rz*w.x - rx*w.z);
        const GpuReal az = scale*(rx*w.y - ry*w.x);
        if (!finiteDevice(ax) || !finiteDevice(ay) || !finiteDevice(az))
            return {GpuReal(0), GpuReal(0), GpuReal(0)};
        return {ax, ay, az};
    }
};

template<class Wall, bool WallDrag, bool Dispersion, bool Lift>
struct ParticleGasCoupling
{
    static constexpr bool velocity = WallDrag || Dispersion;
    static constexpr bool lift = Lift;
    static constexpr bool sublayerDrag = WallDrag && std::is_same<Wall,ParticleWallSublayerGas>::value;
    static constexpr bool wallScan = !std::is_same<Wall, ParticleCellMeanGas>::value || Dispersion || Lift;

    __device__ static ParticleGasWallHit wall(const DeviceState& s, const int i, const int c)
    {
        if constexpr (wallScan) return nearestParticleGasWall(s, i, c);
        else return {-1, -1, GpuReal(0)};
    }

    template<bool Drag>
    __device__ static ParticleSeenGas seen(const DeviceState& s, const int i, const int c, const ParticleSeenGas& gas)
    {
        return sample(s,i,c,gas,wall(s,i,c));
    }

    __device__ static ParticleSeenGas sample
    (const DeviceState& s,int i,int c,const ParticleSeenGas& gas,const ParticleGasWallHit& hit)
    {
        ParticleSeenGas seenGas = Wall::template seenAt<WallDrag>(s, i, c, gas, hit);
        if constexpr (Dispersion) seenGas = ParticleEddyDispersion::apply(s, i, c, seenGas, hit);
        return seenGas;
    }

};

template<bool WallFunction>
__global__ void publishParticleNearWallFaceKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    const int b = blockIdx.x*blockDim.x + threadIdx.x;
    const int f = s.nInternalFaces + b;
    if (f >= s.nFaces) return;
    GpuReal* out = s.particleNearWallFace + std::size_t(b)*particleNearWallFaceValues;
    if (s.riemannBoundaryKind[f] != 2)
    {
        out[2] = GpuReal(-1);
        return;
    }
    const int own = s.faceOwner[f];
    const GpuReal cellT = particlePrimitiveGas(s, own).T;
    const bool fixedT = s.riemannBoundaryTFix[f] != 0;
    const bool fixedU = s.riemannBoundaryUFix[f] != 0;
    const GpuReal wallT = fixedT ? GpuReal(s.riemannBoundaryT[f]) : cellT;
    const GpuReal delta = GpuReal(s.deltaCoeffs[f]);
    GpuReal gradient = (cellT - wallT)*delta;
    GpuReal inverseLength = delta;
    out[6]=GpuReal(0);
    if constexpr (WallFunction)
    {
        const GpuReal muWall = GpuReal(ugkwp::gasFaceMolecularViscosity(s, f, own, -1));
        const auto wall = evaluateCompressibleSstWallFace(s, f, own, muWall);
        if (!wall.valid || !(wall.molecularConductivity > GpuReal(0)) || !(muWall > GpuReal(0)))
        {
            out[2] = GpuReal(-1);
            return;
        }
        out[6]=fmax(GpuReal(0),cellT-wallT+GpuReal(wall.recoveryRise));
        gradient = fixedT ? GpuReal(wall.heatFlux)/GpuReal(wall.molecularConductivity) : GpuReal(0);
        inverseLength = delta*(muWall + GpuReal(wall.dynamicViscosity))/muWall;
    }
    out[0] = wallT;
    out[1] = gradient;
    out[2] = inverseLength;
    out[3] = fixedU ? GpuReal(s.riemannBoundaryUx[f]) : GpuReal(0);
    out[4] = fixedU ? GpuReal(s.riemannBoundaryUy[f]) : GpuReal(0);
    out[5] = fixedU ? GpuReal(s.riemannBoundaryUz[f]) : GpuReal(0);
}

__device__ __forceinline__ void advanceParticleEddyClock
(const DeviceState& s, int i, int c, GPU_OPERATOR_TIME dt)
{
    if (!s.particleNearWall.dispersion || !(dt > 0)) return;
    const double omega = double(finiteOr(s.omega[c], GPU_R(0.0)));
    if (omega > 0.0)
        s.particleEddyClock[i] += double(dt)*0.045*omega/double(s.particleNearWall.dispersionTimeScale);
}

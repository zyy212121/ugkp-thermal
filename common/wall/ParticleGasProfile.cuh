#pragma once
#include "ParticleWallPlaneIndices.cuh"
#include "ParticleSeenGas.cuh"
#include <cstddef>

constexpr int particleNearWallFaceValues = 7;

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
    const int wall = s.particleDynamics.wallPlanes[c].x;
    if (wall == noParticleWallPlane)
    {
        return best;
    }
    const GPU_OPERATOR_GEOMETRY x = s.px[i];
    const GPU_OPERATOR_GEOMETRY y = s.py[i];
    const GPU_OPERATOR_GEOMETRY z = s.pz[i];
    if (wall >= 0)
    {
        const GpuReal gap = fmax(-GpuReal(facePlaneDistance(s, wall, x, y, z)), GpuReal(0));
        best = {s.cellFaceId[wall], wall, gap};
    }
    else
    {
        const int start = s.cellPlaneStart[c];
        const int count = s.cellPlaneCount[c];
        for (int k = 0; k < count; ++k)
        {
            const int plane = start + k;
            const int f = s.cellFaceId[plane];
            if (f < s.nInternalFaces || f >= s.nFaces || s.particleDynamics.flow.kind[f] != 2) continue;
            const GpuReal gap = fmax(-GpuReal(facePlaneDistance(s, plane, x, y, z)), GpuReal(0));
            if (best.face < 0 || gap < best.height) best = {f, plane, gap};
        }
    }
    if (best.face >= 0)
        best.height += GpuReal(0.5)*GpuReal(clampMin(finiteOr(s.pd[i], s.particleDiameterFallback), GPU_R(1e-12f)));
    return best;
}

__device__ __forceinline__ const GpuReal* particleNearWallFaceProfile(const DeviceState& s, const ParticleGasWallHit& hit)
{
    return s.particleDynamics.faceProfile + std::size_t(hit.face - s.nInternalFaces)*particleNearWallFaceValues;
}

__device__ __forceinline__ GpuReal particleNearWallMomentumFraction(const GpuReal* face, GpuReal height)
{
    return face[2] >= GpuReal(0) ? fmin(face[2]*height, GpuReal(1)) : GpuReal(1);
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
        const GpuReal momentum = particleNearWallMomentumFraction(face,height);
        gas.sublayerWeight=momentum;
        gas.wallDrag=momentum<GpuReal(1);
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

struct ParticleLayerCoordinate
{
    int node;
    GpuReal weight;
};

__device__ __forceinline__ ParticleLayerCoordinate particleLayerCoordinate
(
    const GpuReal height, const GpuReal distance, const GpuReal stretch, const int nodes
)
{
    const GpuReal intervals = GpuReal(nodes - 1);
    const int k = min(int(pow(height/distance, GpuReal(1)/stretch)*intervals), nodes - 2);
    const GpuReal y0 = distance*pow(GpuReal(k)/intervals, stretch);
    const GpuReal y1 = distance*pow(GpuReal(k + 1)/intervals, stretch);
    return {k, y1 > y0 ? clampRange((height - y0)/(y1 - y0), GpuReal(0), GpuReal(1)) : GpuReal(0)};
}

__device__ __forceinline__ int particleWallLayerSlot(const DeviceState& s, int face)
{
    const auto& layer=s.particleDynamics.flow;
    if (!layer.faceSlot || !layer.history || !layer.frame) return -1;
    const int slot=layer.faceSlot[face];
    if (slot<0 || slot>=layer.layers) return -1;
    const auto& frame=layer.frame[slot];
    return frame.valid && frame.nodes>=2 && GpuReal(frame.distance)>GpuReal(0)
        && GpuReal(frame.stretch)>GpuReal(0) ? slot : -1;
}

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
        const auto& layer = s.particleDynamics.flow;
        const int slot = particleWallLayerSlot(s,hit.face);
        if (slot < 0) return particleSublayerGas<Drag>(fallback, hit.height, gas);
        const auto& frame = layer.frame[slot];
        const int nodes = frame.nodes;
        const GpuReal distance = GpuReal(frame.distance);
        const GpuReal stretch = GpuReal(frame.stretch);
        if (hit.height >= distance) return gas;
        constexpr int B = ugkwp::compiledGasSpecies + 4;
        const auto pos = particleLayerCoordinate(hit.height, distance, stretch, nodes);
        const int k = pos.node;
        const GpuReal w = pos.weight;
        const GpuReal* lower = layer.history + (std::size_t(slot)*nodes + k)*B;
        const GpuReal* upper = lower + B;
        ParticleSeenGas seen = gas;
        seen.T = GpuReal(frame.temperature) + lower[2] + w*(upper[2] - lower[2]);
        const GpuReal weight = fmin(hit.height*fallback[2], (distance - hit.height)*fallback[1]);
        seen.T = clampRange(seen.T + weight*fallback[6], fmin(seen.T, gas.T), fmax(seen.T, gas.T));
        if constexpr (Drag)
        {
            const GpuReal nx = GpuReal(frame.normal[0]), ny = GpuReal(frame.normal[1]), nz = GpuReal(frame.normal[2]);
            const GpuReal wallN=fallback[3]*nx+fallback[4]*ny+fallback[5]*nz;
            const GpuReal normal = wallN+(gas.ux*nx + gas.uy*ny + gas.uz*nz-wallN)
               *fmin(GpuReal(s.deltaCoeffs[hit.face])*hit.height, GpuReal(1));
            seen.wallDrag=true;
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

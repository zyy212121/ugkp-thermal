#pragma once

constexpr int noParticleWallPlane = -1;
constexpr int multipleParticleWallPlanes = -2;

__device__ __forceinline__ int2 particleWallPlaneIndices
(
    const DeviceState& s, int c, bool gasWall, bool lens
)
{
    int gas = noParticleWallPlane, contact = noParticleWallPlane;
    const int begin = s.cellPlaneStart[c], end = begin + s.cellPlaneCount[c];
    for (int p = begin; p < end; ++p)
    {
        if (gasWall)
        {
            const int face = s.cellFaceId[p];
            if (face >= s.nInternalFaces && face < s.nFaces && s.particleDynamics.flow.kind[face] == 2)
                gas = gas == noParticleWallPlane ? p : multipleParticleWallPlanes;
        }
#if GPU_OPERATOR_THERMAL
        if (lens && s.cellFaceKind[p] == ParticleFaceKinds::contact)
            contact = contact == noParticleWallPlane ? p : multipleParticleWallPlanes;
#endif
    }
    return make_int2(gas, contact);
}

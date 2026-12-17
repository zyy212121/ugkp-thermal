
    GPU_MOMENT_REAL rho = GPU_MOMENT_R(0.0);
    GPU_MOMENT_REAL momX = GPU_MOMENT_R(0.0);
    GPU_MOMENT_REAL momY = GPU_MOMENT_R(0.0);
    GPU_MOMENT_REAL momZ = GPU_MOMENT_R(0.0);
    GPU_MOMENT_REAL energy = GPU_MOMENT_R(0.0);
    GPU_MOMENT_REAL diameter = GPU_MOMENT_R(0.0);
    GPU_MOMENT_REAL heat = GPU_MOMENT_R(0.0);
    GPU_MOMENT_COUNT_TYPE GPU_MOMENT_COUNT = GPU_MOMENT_R(0.0);

    for (unsigned int cursor = static_cast<unsigned int>(GPU_MOMENT_BEGIN) + threadIdx.x;
         cursor < static_cast<unsigned int>(end); cursor += blockDim.x)
    {
        const int pos = static_cast<int>(cursor);
        const int i=IndexedSurvivors ? ugkp::particleBaseSlot(s,pos) : s.sortedParticleIndex[pos];
        if (i<0 || i>=s.particleCapacity) continue;
        if constexpr (!IndexedSurvivors)
            if (s.pStatus[i]!=1 || s.pCellId[i]!=c) continue;

#include "GpuParticleMomentContribution.inl"
        rho += m;
        momX += m*ux;
        momY += m*uy;
        momZ += m*uz;
        energy += particleEnergy;
        diameter += m*d;
        heat += particleHeat;
        #if GPU_MOMENT_GATHER
        if constexpr (GatherSurvivors) copyCellLocalParticle(s, i, c, pos);
#endif
        ++GPU_MOMENT_COUNT;
    }


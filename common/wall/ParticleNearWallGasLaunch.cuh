#pragma once

template<class Seen>
inline void bindParticleNearWallKernels(DeviceState* s)
{
#ifdef GPU_PAIRED_PARTICLE_HEAT
    s->pairedMobile = reinterpret_cast<const void*>(correctPoissonThermalizedMobileParticlesKernel<true, Seen, Seen::velocity>);
    s->pairedStuck = reinterpret_cast<const void*>(correctPoissonThermalizedStuckParticlesKernel<true, Seen, Seen::velocity>);
#endif
    bindParticleGasExchange<Seen>(s);
}

template<class Wall, bool WallDrag, bool Dispersion>
inline void bindParticleGasCouplingLift(DeviceState* s)
{
    if (s->particleDynamics.lift) bindParticleNearWallKernels<ParticleGasCoupling<Wall, WallDrag, Dispersion, true>>(s);
    else bindParticleNearWallKernels<ParticleGasCoupling<Wall, WallDrag, Dispersion, false>>(s);
}

template<class Wall, bool WallDrag>
inline void bindParticleGasCouplingDispersion(DeviceState* s)
{
    if (s->particleDynamics.dispersion) bindParticleGasCouplingLift<Wall, WallDrag, true>(s);
    else bindParticleGasCouplingLift<Wall, WallDrag, false>(s);
}

template<class Wall>
inline void bindParticleGasCouplingWall(DeviceState* s)
{
    if (s->particleDynamics.drag) bindParticleGasCouplingDispersion<Wall, true>(s);
    else bindParticleGasCouplingDispersion<Wall, false>(s);
}

inline void bindParticleCellMeanGasKernels(DeviceState* s)
{
    auto& k = s->particleDynamics;
    k.faces = nullptr;
    k.source = 0;
    bindParticleNearWallKernels<ParticleCellMeanGas>(s);
}

inline int resolveParticleNearWallGasKernels(DeviceState* s)
{
    auto& k = s->particleDynamics;
    if (!k.mode && !k.dispersion && !k.lift)
    {
        bindParticleCellMeanGasKernels(s);
        return 0;
    }
    if (k.dispersion && (s->hostTurbulenceModel != 3 || !s->sstConfigured || !s->k || !s->omega))
    {
        setLastErrorText("particle turbulent dispersion requires the resident kOmegaSST k and omega fields");
        return 1;
    }
    if (k.dispersion && (!(k.dispersionTimeScale > GpuReal(0)) || !std::isfinite(double(k.dispersionTimeScale))))
    {
        setLastErrorText("particle turbulent dispersion timeScaleConstant must be positive");
        return 1;
    }
    if (!k.flow.kind) k.flow=ugkp::exchange::particleGasFlow(*s);
    const int boundaryFaces = s->nFaces - s->nInternalFaces;
    if ((k.lift && !k.flow.gradients()) || (boundaryFaces && !k.flow.boundary()))
    {
        setLastErrorText("particle dynamics requires complete velocity gradients and wall fields");
        return 1;
    }
    int rc = 0;
    if (!k.wallPlanes && s->nCells > 0)
        rc |= allocate(k.wallPlanes,std::size_t(s->nCells),"cudaMalloc cell wall planes");
    if (!k.faceProfile && boundaryFaces > 0)
        rc |= allocate(k.faceProfile, std::size_t(boundaryFaces)*particleNearWallFaceValues,
            "cudaMalloc particle near-wall face profile");
    if (!k.exchangeScratch && s->particleCapacity>0)
    {
        const auto slots=MobileExchangeView::fields*std::size_t(s->particleCapacity);
        rc |= allocate(k.exchangeScratch,slots,"cudaMalloc mobile exchange responses");
    }
    if (k.dispersion && !k.eddyClock && s->particleCapacity > 0)
    {
        if (s->nBoundarySources > ugkp::exchange::eddySourceLimit)
        {
            setLastErrorText("too many boundary sources for particle eddy identities");
            return 1;
        }
        const auto n = std::size_t(s->particleCapacity);
        const auto sources = std::size_t(s->nBoundarySources);
        rc |= allocate(k.eddyClock,n,"cudaMalloc particle eddy clocks");
        if (!s->csrCellLocalPathEnabled)
            rc |= allocate(k.compactEddyClock,n,"cudaMalloc compact particle eddy clocks");
        if (sources)
            rc |= allocate(k.eddySerial,sources,"cudaMalloc injection sequence");
        if (!rc && (cudaMemset(k.eddyClock,0,n*sizeof(double)) != cudaSuccess ||
            (sources && cudaMemset(k.eddySerial,0,sources*sizeof(unsigned long long)) != cudaSuccess)))
        {
            setLastErrorText("clear particle eddy history");
            return 1;
        }
    }
    if (rc) return 1;
    if (k.lift && !k.spin && s->nCells > 0)
    {
        if (allocate(k.spin, std::size_t(s->nCells), "cudaMalloc cell vorticity")) return 1;
    }
    if (k.dispersion && !k.cellEddy && s->nCells > 0)
    {
        if (allocate(k.cellEddy, std::size_t(s->nCells), "cudaMalloc cell eddy parameters")) return 1;
    }
    if (k.dispersion && !k.eddySample && s->particleCapacity > 0)
    {
        const auto n = std::size_t(s->particleCapacity);
        GpuReal* samples = nullptr;
        if (allocate(samples,4*n,"cudaMalloc particle eddy samples")) return 1;
        const auto err = cudaMemset(samples,0,n*sizeof(*samples));
        if (err != cudaSuccess)
        {
            release(samples);
            setLastError("clear particle eddy cache",err);
            return 1;
        }
        k.eddySample = samples;
    }
    const bool wallFunction = s->hostTurbulenceModel == 3
        && ugkwp::gaswall::usesAlgebraicWallFunction(k.flow.wallTreatment);
    const bool layerProfile = k.flow.layerProfile();
    k.faces = layerProfile
      ? reinterpret_cast<const void*>(publishParticleNearWallFaceKernel<false, true>)
      : wallFunction
      ? reinterpret_cast<const void*>(publishParticleNearWallFaceKernel<true, false>)
      : reinterpret_cast<const void*>(publishParticleNearWallFaceKernel<false, false>);
    if (k.mode == 0)
    {
        bindParticleGasCouplingDispersion<ParticleCellMeanGas, false>(s);
        k.source = 0;
    }
    else if (layerProfile)
    {
        bindParticleGasCouplingWall<ParticleWallLayerProfileGas>(s);
        k.source = 3;
    }
    else
    {
        bindParticleGasCouplingWall<ParticleWallSublayerGas>(s);
        k.source = wallFunction ? 2 : 1;
    }
    return 0;
}

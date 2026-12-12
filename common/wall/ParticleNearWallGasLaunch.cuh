#pragma once

template<class Seen>
inline void bindParticleNearWallKernels(DeviceState* s)
{
    constexpr bool Drag = Seen::velocity;
    auto& k = s->particleNearWall;
    k.pairedMobile = reinterpret_cast<const void*>(correctPoissonThermalizedMobileParticlesKernel<true, Seen, Drag>);
    k.pairedStuck = reinterpret_cast<const void*>(correctPoissonThermalizedStuckParticlesKernel<true, Seen, Drag>);
    bindParticleGasExchange<Seen>(s);
}

template<class Wall, bool WallDrag, bool Dispersion>
inline void bindParticleGasCouplingLift(DeviceState* s)
{
    if (s->particleNearWall.lift) bindParticleNearWallKernels<ParticleGasCoupling<Wall, WallDrag, Dispersion, true>>(s);
    else bindParticleNearWallKernels<ParticleGasCoupling<Wall, WallDrag, Dispersion, false>>(s);
}

template<class Wall, bool WallDrag>
inline void bindParticleGasCouplingDispersion(DeviceState* s)
{
    if (s->particleNearWall.dispersion) bindParticleGasCouplingLift<Wall, WallDrag, true>(s);
    else bindParticleGasCouplingLift<Wall, WallDrag, false>(s);
}

template<class Wall>
inline void bindParticleGasCouplingWall(DeviceState* s)
{
    if (s->particleNearWall.drag) bindParticleGasCouplingDispersion<Wall, true>(s);
    else bindParticleGasCouplingDispersion<Wall, false>(s);
}

inline void bindParticleCellMeanGasKernels(DeviceState* s)
{
    auto& k = s->particleNearWall;
    k.faces = nullptr;
    k.source = 0;
    bindParticleNearWallKernels<ParticleCellMeanGas>(s);
}

inline int resolveParticleNearWallGasKernels(DeviceState* s)
{
    bindParticleCellMeanGasKernels(s);
    auto& k = s->particleNearWall;
    if (k.mode == 0 && !k.dispersion && !k.lift) return 0;
    if (k.dispersion && (s->turbulenceModel != 3 || !s->k || !s->omega))
    {
        setLastErrorText("particle turbulent dispersion requires the resident kOmegaSST k and omega fields");
        return 1;
    }
    if (k.dispersion && !(k.dispersionTimeScale > GpuReal(0)))
    {
        setLastErrorText("particle turbulent dispersion timeScaleConstant must be positive");
        return 1;
    }
    const int boundaryFaces = s->nFaces - s->nInternalFaces;
    int rc = 0;
    if (!s->particleNearWallFace && boundaryFaces > 0)
        rc |= allocate(s->particleNearWallFace, std::size_t(boundaryFaces)*particleNearWallFaceValues,
            "cudaMalloc particle near-wall face profile");
    if (!s->mobileExchangeScratch && s->particleCapacity>0)
    {
        const auto slots=MobileExchangeView::fields*std::size_t(s->particleCapacity);
        rc |= allocate(s->mobileExchangeScratch,slots,"cudaMalloc mobile exchange responses");
    }
    if (k.dispersion && !s->particleEddyClock && s->particleCapacity > 0)
    {
        if (s->nBoundarySources > (1 << 24) || !std::isfinite(double(k.dispersionTimeScale)))
        {
            setLastErrorText("invalid eddy interaction time scale or boundary source count");
            return 1;
        }
        const auto n = std::size_t(s->particleCapacity);
        const auto sources = std::size_t(s->nBoundarySources);
        rc |= allocate(s->particleEddyClock,n,"cudaMalloc particle eddy clocks");
        if (!s->csrCellLocalPathEnabled)
            rc |= allocate(s->compactParticleEddyClock,n,"cudaMalloc compact particle eddy clocks");
        if (sources)
            rc |= allocate(s->particleEddySerial,sources,"cudaMalloc injection sequence");
        if (!rc && (cudaMemset(s->particleEddyClock,0,n*sizeof(double)) != cudaSuccess ||
            (sources && cudaMemset(s->particleEddySerial,0,sources*sizeof(unsigned long long)) != cudaSuccess)))
        {
            setLastErrorText("clear particle eddy history");
            return 1;
        }
    }
    if (rc) return 1;
    if (k.lift && !s->couplingSpin && s->nCells > 0)
    {
        if (allocate(s->couplingSpin, std::size_t(s->nCells), "cudaMalloc cell vorticity")) return 1;
    }
    if (k.dispersion && !s->particleCellEddy && s->nCells > 0)
    {
        if (allocate(s->particleCellEddy, std::size_t(s->nCells), "cudaMalloc cell eddy parameters")) return 1;
    }
    if (k.dispersion && !s->particleEddySample && s->particleCapacity > 0)
    {
        const auto n = std::size_t(s->particleCapacity);
        double2* samples = nullptr;
        if (allocate(samples,3*n,"cudaMalloc particle eddy samples")) return 1;
        const auto err = cudaMemset(samples,0,n*sizeof(double2));
        if (err != cudaSuccess)
        {
            release(samples);
            setLastError("clear particle eddy sample tags",err);
            return 1;
        }
        s->particleEddySample = samples;
    }
    const bool wallFunction = s->turbulenceModel == 3
        && ugkwp::gaswall::usesAlgebraicWallFunction(s->sstWallTreatment);
    const bool layerProfile = s->gasBoundaryLayer.enabled && s->gasBoundaryLayer.faceSlot
        && s->gasBoundaryLayerModel.acceptedHistory && s->gasBoundaryLayerModel.acceptedFrame;
    k.faces = wallFunction
      ? reinterpret_cast<const void*>(publishParticleNearWallFaceKernel<true>)
      : reinterpret_cast<const void*>(publishParticleNearWallFaceKernel<false>);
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

inline int launchParticleNearWallPreparation(DeviceState* s, cudaStream_t stream, const GpuTime dt)
{
    const auto& k = s->particleNearWall;
    if (!k.faces) return 0;
    cudaError_t err=cudaSuccess;
    const int boundaryFaces = s->nFaces - s->nInternalFaces;
    if (boundaryFaces > 0)
    {
        err = launchParticleKernel(k.faces, (boundaryFaces + 255)/256, 256, stream, s->deviceState);
        if (err != cudaSuccess) { setLastError("publish particle near-wall face profile", err); return 1; }
    }
    return 0;
}

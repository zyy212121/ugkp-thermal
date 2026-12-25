#pragma once
#include "GpuPrecisionTypes.H"
#include "gasTransport/GasBuildConfig.H"

namespace ugkwp::gaswall { template<int N> struct WallHistoryFrame; }

namespace ugkp::exchange {
struct ParticleGasFlow
{
    const GpuReal *gradUzY=nullptr,*gradUyZ=nullptr,*gradUxZ=nullptr,
        *gradUzX=nullptr,*gradUyX=nullptr,*gradUxY=nullptr;
    const int *kind=nullptr,*fixedU=nullptr,*fixedT=nullptr;
    const GpuReal *ux=nullptr,*uy=nullptr,*uz=nullptr,*temperature=nullptr;
    const int* faceSlot=nullptr;
    const GpuReal* history=nullptr;
    const ugkwp::gaswall::WallHistoryFrame<ugkwp::compiledGasSpecies>* frame=nullptr;
    int layers=0, wallTreatment=0;
    const bool* movingMesh=nullptr;
    const GpuReal* movingCarrierNormal=nullptr;

    bool layerProfile() const { return layers>0 && faceSlot && history && frame; }
    bool gradients() const { return gradUzY && gradUyZ && gradUxZ && gradUzX && gradUyX && gradUxY; }
    bool boundary() const { return kind && fixedU && fixedT && ux && uy && uz && temperature; }
};

template<class Gas>
inline ParticleGasFlow particleGasFlow(const Gas& gas)
{
    const auto& layer=gas.gasBoundaryLayer;
    const auto& model=gas.gasBoundaryLayerModel;
    return {gas.gradUzY,gas.gradUyZ,gas.gradUxZ,gas.gradUzX,gas.gradUyX,gas.gradUxY,
        gas.riemannBoundaryKind,gas.riemannBoundaryUFix,gas.riemannBoundaryTFix,
        gas.riemannBoundaryUx,gas.riemannBoundaryUy,gas.riemannBoundaryUz,gas.riemannBoundaryT,
        layer.faceSlot,model.candidateHistory,model.candidateFrame,
        layer.enabled?layer.count:0,gas.sstWallTreatment};
}
}

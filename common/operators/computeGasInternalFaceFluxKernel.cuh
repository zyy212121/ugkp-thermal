#pragma once
#include "periodicFaceFlux.cuh"
#include "GpuWallEnergySink.cuh"
#include "gasTransport/GasGeometryValidation.H"
#include "gasTransport/GasResidentInterval.H"

template<bool IncludeTurbulence,ugkwp::FaceThermo Mode,bool UpwindInterior,class GasState>
__global__ void
#if defined(__maxnreg__)
__maxnreg__(sizeof(GPU_OPERATOR_REAL)==sizeof(float) ? 128 : 255)
#endif
computeGasInternalFaceFluxKernel(GasState* sp, const GPU_OPERATOR_TIME requestedDt, const bool nativeRefinement,const int firstFace)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const GPU_OPERATOR_TIME dt=ugkwp::gasResidentStepDt(s,requestedDt);
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    const int count=UpwindInterior?s.nInternalFaces:s.nFaces-firstFace;
    if(i>=static_cast<unsigned>(count))return;
    const int f=UpwindInterior?int(i):firstFace+int(i);
    if constexpr (IncludeTurbulence && !UpwindInterior)
        if (s.turbulenceModel==3 && f>=s.nInternalFaces) s.sstPhiRhoK[f]=GPU_OPERATOR_R(0.0);

#ifdef UGKP_BOUNDARY_FLUX_TRACE
    if constexpr (!UpwindInterior && ugkp::boundary::Capability<GasState>::value)
        if (f >= s.nInternalFaces && s.gasBoundaryProgram.faces
            && s.gasBoundaryProgram.faces[f].function[ugkp::boundary::Temperature] >= 0)
            printf("BOUNDARY_FLUX_INPUT %d %.17g %.17g %.17g %.17g %.17g %.17g\n",
                f, double(dt), double(s.riemannBoundaryT[f]), double(s.riemannBoundaryP[f]),
                double(s.riemannBoundaryUx[f]), double(s.riemannBoundaryUy[f]), double(s.riemannBoundaryUz[f]));
#endif
    (void)dt;
    GPU_OPERATOR_REAL* wallHeat = nullptr;
    if constexpr (!UpwindInterior && HasBoundaryHeatPower<GasState>::value)
    {
        if (f >= s.nInternalFaces)
        {
            auto& power = s.boundaryHeatPower[f - s.nInternalFaces];
            power = GPU_OPERATOR_R(0.0);
            if (s.boundaryShear) s.boundaryShear[f-s.nInternalFaces]=0;
            if (usesExplicitWallHeat(s, f)) wallHeat = &power;
        }
    }
    GPU_OPERATOR_REAL mass,x,y,z,energy;
    const bool ok=computeRiemannGasFaceFluxDevice<IncludeTurbulence,Mode,UpwindInterior>(
        s,f,mass,x,y,z,energy,nativeRefinement,false,wallHeat);
    s.gasPhiRho[f]=mass;
    s.gasPhiRhoUx[f]=x;
    s.gasPhiRhoUy[f]=y;
    s.gasPhiRhoUz[f]=z;
    s.gasPhiRhoE[f]=energy;
    if(!ok){
        if constexpr(ugkwp::GasStateTraits<GasState>::speciesCount>0)
            if(ugkwp::faceMixture<Mode>(s)&&s.gasSpecies.flux)
                for(int k=0;k<ugkwp::GasStateTraits<GasState>::speciesCount;++k)
                    s.gasSpecies.flux[k*s.nFaces+f]=GPU_OPERATOR_R(0);
        return;
    }
    if constexpr (!UpwindInterior && HasBoundaryHeatPower<GasState>::value)
    {
        if (!wallHeat) return;
        const int slot=ugkwp::gasBoundaryLayerFaceSlot(s,f);
        if (slot<0) return;
        const auto q=s.gasBoundaryLayerModel.output[slot].conductiveHeatFlux;
        *wallHeat=-gasWallExposedAreaFraction(s,f)*q*s.magSf[f];
        if (!finiteDevice(*wallHeat))
            ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
    }
}

template<class Cell,class Operation>
inline auto withGasFaceKernels(int turbulenceModel,bool mixture,const Operation& apply)
{
    using Mode=ugkwp::FaceThermo;
    const auto select=[&](auto tag){
        constexpr bool turbulent=decltype(tag)::value;
        if(mixture)
            return apply(computeGasInternalFaceFluxKernel<turbulent,Mode::Mixture,true,Cell>,
                         computeGasInternalFaceFluxKernel<turbulent,Mode::Mixture,false,Cell>);
        return apply(computeGasInternalFaceFluxKernel<turbulent,Mode::Single,true,Cell>,
                     computeGasInternalFaceFluxKernel<turbulent,Mode::Single,false,Cell>);
    };
    return turbulenceModel?select(std::true_type{}):select(std::false_type{});
}

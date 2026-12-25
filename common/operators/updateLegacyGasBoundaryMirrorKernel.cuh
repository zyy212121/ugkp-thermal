#pragma once
#include "GpuOperatorContract.cuh"
#include "evaluateResidentBoundary.cuh"
#include "gasTransport/GasResidentInterval.H"

template<bool riemann,class GasState>
__device__ void mirrorGasBoundaryFace(GasState& s,int face)
{
    const int kind=(riemann?s.riemannBoundaryKind:s.gasBoundaryKind)[face];
    if(kind==3 || kind==4)return;
    const int cell=kind==5?coupledFaceNeighbour(s,face):s.faceOwner[face];
    if(cell<0 || cell>=s.nCells)return;

    if(!(riemann?s.riemannBoundaryRhoFix:s.gasBoundaryRhoFix)[face])
        (riemann?s.riemannBoundaryRho:s.gasBoundaryRho)[face]=s.rho[cell];
    if(!(riemann?s.riemannBoundaryUFix:s.gasBoundaryUFix)[face])
    {
        (riemann?s.riemannBoundaryUx:s.gasBoundaryUx)[face]=s.Ux[cell];
        (riemann?s.riemannBoundaryUy:s.gasBoundaryUy)[face]=s.Uy[cell];
        (riemann?s.riemannBoundaryUz:s.gasBoundaryUz)[face]=s.Uz[cell];
    }
    if(!(riemann?s.riemannBoundaryTFix:s.gasBoundaryTFix)[face])
        (riemann?s.riemannBoundaryT:s.gasBoundaryT)[face]=s.Tgas[cell];
    if(!(riemann?s.riemannBoundaryPFix:s.gasBoundaryPFix)[face]
        && !(riemann?s.riemannBoundaryPWave:s.gasBoundaryPWave)[face])
        (riemann?s.riemannBoundaryP:s.gasBoundaryP)[face]=s.p[cell];
}

template<bool legacy,bool riemann,class GasState>
__device__ void updateGasBoundaryMirrors(GasState* sp,GPU_OPERATOR_TIME requestedTime)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    const int face=sp->nInternalFaces+blockIdx.x*blockDim.x+threadIdx.x;
    if(face>=sp->nFaces)return;
    const auto time=ugkwp::gasResidentStageTime(*sp,requestedTime);
    bool scheduled=false;
    if(evaluateResidentBoundary(*sp,face,time,legacy&&riemann?&scheduled:nullptr))return;
    if constexpr(legacy)mirrorGasBoundaryFace<false>(*sp,face);
    if constexpr(legacy && riemann)
    {
        // A scheduled component can have a different mirror flag in each view.
        // Restore its prescribed value after updating the legacy view, as in two launches.
        if(scheduled)evaluateResidentBoundary<false>(*sp,face,time);
    }
    if constexpr(riemann)mirrorGasBoundaryFace<true>(*sp,face);
}

template<class GasState>
__global__ void updateLegacyGasBoundaryMirrorKernel(GasState* sp,GPU_OPERATOR_TIME time)
{
    updateGasBoundaryMirrors<true,false>(sp,time);
}

template<class GasState>
__global__ void updateRiemannBoundaryMirrorKernel(GasState* sp,GPU_OPERATOR_TIME time=GPU_OPERATOR_TIME(0))
{
    updateGasBoundaryMirrors<false,true>(sp,time);
}

template<class GasState>
__global__ void updateBothGasBoundaryMirrorsKernel(GasState* sp,GPU_OPERATOR_TIME time)
{
    updateGasBoundaryMirrors<true,true>(sp,time);
}

#include "reconstructGasMixtureFace.cuh"

template<ugkwp::FaceThermo Mode,bool Upwind,class GasState>
__device__ __forceinline__ GasPrimDevice reconstructGasCellToFace
(
    const GasState& s,
    const int c,
    const int f,
    const bool nativeRefinement=false, bool* evaluated=nullptr,
    GPU_OPERATOR_REAL* reconstructedMassFractions=nullptr,
    GPU_OPERATOR_REAL* reconstructedGasConstant=nullptr
)
{
    if(evaluated)*evaluated=false;
    if(!gasReconstructionStorageAvailable<Upwind>(s,c,f))
    {
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return GasPrimDevice{};
    }
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 0)
        if (ugkwp::faceMixture<Mode>(s))
        {
            GasPrimDevice face=gasCellPrimitive(s,c);
            GPU_OPERATOR_REAL y[ugkwp::GasStateTraits<GasState>::speciesCount];
            bool complete=false;
            if(!reconstructGasMixtureFace<Upwind>(s,c,f,face,
                reconstructedMassFractions?reconstructedMassFractions:y,
                nativeRefinement,&complete,reconstructedGasConstant))
                ugkwp::gasRecordFaceFailure(s,f,!nativeRefinement&&!complete
                    ?ugkwp::GasTransportCode::InvalidStorage:ugkwp::GasTransportCode::InvalidThermodynamics);
            if(evaluated)*evaluated=complete;
            return face;
        }
    if(evaluated)*evaluated=true;
    if (Upwind || s.gasReconstruction != 1)
    {
        return makeGasPrimDevice
        (
            s.rho[c],
            s.Ux[c],
            s.Uy[c],
            s.Uz[c],
            s.p[c],
            s.Rgas,
            s.rhoMin,
            s.TgasMin
        );
    }

    GPU_OPERATOR_GEOMETRY mappedCx = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_GEOMETRY mappedCy = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_GEOMETRY mappedCz = GPU_OPERATOR_R(0.0);
    periodicMappedCellCentre(s, f, c, mappedCx, mappedCy, mappedCz);
    const GPU_OPERATOR_REAL dx = GPU_OPERATOR_R(s.faceCx[f] - mappedCx);
    const GPU_OPERATOR_REAL dy = GPU_OPERATOR_R(s.faceCy[f] - mappedCy);
    const GPU_OPERATOR_REAL dz = GPU_OPERATOR_R(s.faceCz[f] - mappedCz);
    GPU_OPERATOR_REAL rhoIncrement = s.gasGradientLimiterRho[c]
      *(s.gradRhoX[c]*dx + s.gradRhoY[c]*dy + s.gradRhoZ[c]*dz);
    GPU_OPERATOR_REAL pressureIncrement = s.gasGradientLimiterP[c]
      *(s.gradPx[c]*dx + s.gradPy[c]*dy + s.gradPz[c]*dz);
    GPU_OPERATOR_REAL uxIncrement = s.gasGradientLimiterUx[c]
      *(s.gradUxX[c]*dx + s.gradUxY[c]*dy + s.gradUxZ[c]*dz);
    GPU_OPERATOR_REAL uyIncrement = s.gasGradientLimiterUy[c]
      *(s.gradUyX[c]*dx + s.gradUyY[c]*dy + s.gradUyZ[c]*dz);
    GPU_OPERATOR_REAL uzIncrement = s.gasGradientLimiterUz[c]
      *(s.gradUzX[c]*dx + s.gradUzY[c]*dy + s.gradUzZ[c]*dz);


    const GPU_OPERATOR_REAL rho = s.rho[c] + rhoIncrement;
    const GPU_OPERATOR_REAL ux = s.Ux[c] + uxIncrement;
    const GPU_OPERATOR_REAL uy = s.Uy[c] + uyIncrement;
    const GPU_OPERATOR_REAL uz = s.Uz[c] + uzIncrement;
    const GPU_OPERATOR_REAL p = s.p[c] + pressureIncrement;
    return makeGasPrimDevice
    (
        rho, ux, uy, uz, p, s.Rgas, s.rhoMin, s.TgasMin
    );
}

#include "gasTransport/GasMolecularConductivity.cuh"

#pragma once
#include "gasTransport/GasPoreGeometry.H"
#include "gasTransport/GasPseudoTime.H"
#include "gasTransport/PositiveInventory.H"
#include "GpuWallEnergySink.cuh"
#include "gasTransport/GasGeometryValidation.H"


// The same CSR traversal serves mass and every species. Charge each flux
// to its actual donor. Counterdiffusion can therefore constrain either side
// of a face even when the net mass flux is zero.
template<int N,class GasState>
__device__ inline void gasInventoryBudget(GasState& s,int c,GPU_OPERATOR_TIME dt)
{
    using R=GPU_OPERATOR_REAL;
    using Geometry=std::remove_cv_t<std::remove_reference_t<decltype(s.V[0])>>;
    if(dt<=0){
        s.gasFluxPositivityScale[c]=R(1);
        if constexpr(N>0)for(int k=0;k<N;++k)s.gasSpecies.positivityScale[k*s.nCells+c]=R(1);
        return;
    }
    const int start=s.cellPlaneStart[c],count=s.cellPlaneCount[c];
    bool valid=s.V!=nullptr;
    if constexpr(ugkwp::GasGeometryCapability<GasState>::value)
        if(ugkwp::gasMovingGeometry(s))valid=s.gasGeometry.oldVolume!=nullptr;
    if(!valid||(count>0&&(start<0||!s.cellFaceId))){
        if(!ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return;
    }
    Geometry volume;
    if constexpr(ugkwp::GasGeometryCapability<GasState>::value)
        volume=ugkwp::gasMovingGeometry(s)?Geometry(s.gasGeometry.oldVolume[c]):s.V[c];
    else volume=s.V[c];
    volume*=ugkwp::gasCellAperture(s,c);
    if(!ugkwp::gasFinite(volume)||volume<0){
        ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidGeometry);return;
    }
    R outgoing[N+1]{},held[N+1]{};
    for(int i=0;i<count;++i){
        const int f=s.cellFaceId[start+i];
        if(f<0||f>=s.nFaces){
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidGeometry);return;
        }
        const bool owner=s.faceOwner[f]==c;
        if(!owner&&s.faceNeighbour[f]!=c)continue;
        const R orientation=owner?R(1):R(-1);
        const R opening=ugkwp::gasFaceAperture(s,f);
        const bool coupled=N>0&&f>=s.nInternalFaces&&ugkwp::gasBoundaryLayerFaceSlot(s,f)>=0;
        #pragma unroll
        for(int k=0;k<=N;++k){
            R flux=s.gasPhiRho[f];
            if constexpr(N>0)if(k<N)flux=s.gasSpecies.flux[k*s.nFaces+f];
            if(!ugkwp::gasFinite(flux)){
                using namespace ugkp::diagnostics;
                if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::NonFinite,2673,32,0,
                    EntityKind::Face,f,k==N?-1:k,flux));
                ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);return;
            }
            const R debit=opening*fmax(R(0),orientation*flux);
            if(coupled)held[k]+=debit;
            else outgoing[k]+=debit;
        }
    }
    #pragma unroll
    for(int k=0;k<=N;++k){
        if(!ugkwp::gasFinite(outgoing[k])||!ugkwp::gasFinite(held[k])){
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::NonFiniteState);return;
        }
        R stock=clampMin(s.rho[c]-s.rhoMin,R(0));
        if constexpr(N>0)if(k<N)stock=s.gasSpecies.rho[k*s.nCells+c];
        if(!ugkwp::gasFinite(stock)||stock<R(0)){
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::NegativeInventory);return;
        }
        const R scale=ugkwp::inventoryAfterExchange(stock,volume,dt,held[k],outgoing[k],count);
        if(scale<0){
            using namespace ugkp::diagnostics;
            if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,2672,32,0,
                EntityKind::Cell,c,k==N?-1:k,dt*held[k],stock*volume,0,Quantity::Conservation));
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::NegativeInventory);return;
        }
        if(k==N)s.gasFluxPositivityScale[c]=scale;
        else if constexpr(N>0)s.gasSpecies.positivityScale[k*s.nCells+c]=scale;
    }
}

template<class GasState>
__global__ void computeGasFluxPositivityScaleKernel(GasState* sp,const GPU_OPERATOR_TIME stepDt)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=sp->nCells)return;
    const GPU_OPERATOR_TIME dt=ugkwp::gasCellTimeStep(*sp,c,stepDt);
    constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
    if constexpr(N>0)if(ugkwp::mixtureGasActive(*sp)){
        gasInventoryBudget<N>(*sp,c,dt);return;
    }
    gasInventoryBudget<0>(*sp,c,dt);
}

template<bool Strip=false,class GasState>
__global__ void applyGasFluxPositivityScaleKernel(GasState* sp, const bool nativeRefinement=false,
    double ledgerDt=0,bool firstStage=false)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= s.nFaces)
    {
        return;
    }

    const GPU_OPERATOR_REAL phi=s.gasPhiRho[f];
    const int owner=s.faceOwner[f],neighbour=coupledFaceNeighbour(s,f);
    const int donor=phi>0?owner:neighbour;
    GPU_OPERATOR_REAL scale=phi!=0&&donor>=0&&donor<s.nCells
        ?s.gasFluxPositivityScale[donor]:GPU_OPERATOR_R(1);
    if constexpr(ugkwp::GasStateTraits<GasState>::speciesCount>0)
    {
        if(ugkwp::mixtureGasActive(s))
        {
            if(f>=s.nInternalFaces&&ugkwp::gasBoundaryLayerFaceSlot(s,f)>=0)
                scale=GPU_OPERATOR_R(1); // already reserved against the owner
            else for(int k=0;k<ugkwp::GasStateTraits<GasState>::speciesCount;++k)
            {
                const GPU_OPERATOR_REAL flux=s.gasSpecies.flux[k*s.nFaces+f];
                const int from=flux>0?owner:neighbour;
                if(flux!=0&&from>=0&&from<s.nCells)
                    scale=fmin(scale,s.gasSpecies.positivityScale[k*s.nCells+from]);
            }
        }
    }
    scale=clampRange(finiteOr(scale,GPU_OPERATOR_R(0)),GPU_OPERATOR_R(0),GPU_OPERATOR_R(1));
    // Identity scaling preserves all finite fluxes, including signed zero.
    // The wall ledger below consumes the final flux for every scale.
    if (scale != GPU_OPERATOR_R(1.0))
    {
        if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 0)
        {
            if (ugkwp::mixtureGasActive(s))
                for (int k=0; k<ugkwp::GasStateTraits<GasState>::speciesCount; ++k)
                    s.gasSpecies.flux[k*s.nFaces+f]=ugkwp::scaleInventoryFlux(s.gasSpecies.flux[k*s.nFaces+f],scale);
        }
        s.gasPhiRho[f] = ugkwp::scaleInventoryFlux(s.gasPhiRho[f],scale);
        s.gasPhiRhoUx[f] = ugkwp::scaleInventoryFlux(s.gasPhiRhoUx[f],scale);
        s.gasPhiRhoUy[f] = ugkwp::scaleInventoryFlux(s.gasPhiRhoUy[f],scale);
        s.gasPhiRhoUz[f] = ugkwp::scaleInventoryFlux(s.gasPhiRhoUz[f],scale);
        s.gasPhiRhoE[f] = ugkwp::scaleInventoryFlux(s.gasPhiRhoE[f],scale);
    }
    publishLimitedGasWallEnergy(s, f, scale);
    if constexpr (Strip)
    {
        if (f<s.nInternalFaces || !s.particleStuckCandidateMask[f]) return;
        const int b=f-s.nInternalFaces;
        const int slot=ugkwp::gasBoundaryLayerFaceSlot(s,f);
        const auto tau=slot>=0 ? s.gasBoundaryLayer.sst[slot].wallShearStress : s.boundaryShear[b];
        const double accepted=double(tau)*scale*ugkwp::gasFaceAperture(s,f);
        const double dt=ugkwp::gasResidentStepDt(s,ledgerDt);
        auto& clock=s.ownedStripping[b].exposureSeconds;
        const double exposure=(firstStage ? 0.0 : clock)
            +shearExposureTime(accepted,s.shearLaw,dt);
        if (!(accepted>=0 && ::isfinite(accepted) && exposure>=0 && ::isfinite(exposure)))
        {
            using namespace ugkp::diagnostics;
            recordFatal(s.diagnostics,makeRecord(Code::NonFinite,2676,32,0,EntityKind::Face,f,-1,exposure));
            return;
        }
        clock=exposure;
    }
}

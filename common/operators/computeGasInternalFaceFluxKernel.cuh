#pragma once
#include <limits>
#include "GpuWallEnergySink.cuh"
#include "gasTransport/GasGeometryValidation.H"
#include "gasTransport/GasResidentInterval.H"

template<bool IncludeTurbulence,ugkwp::FaceThermo Mode,class GasState>
__global__ void computeGasInternalFaceFluxKernel(GasState* sp, const GPU_OPERATOR_TIME requestedDt, const bool nativeRefinement=false)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const GPU_OPERATOR_TIME dt=ugkwp::gasResidentStepDt(s,requestedDt);
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= s.nFaces)
    {
        return;
    }

    if constexpr (IncludeTurbulence)
        if (s.turbulenceModel==3 && f>=s.nInternalFaces)
            s.sstPhiRhoK[f]=GPU_OPERATOR_R(0.0);

#ifdef UGKP_BOUNDARY_FLUX_TRACE


    if constexpr (ugkp::boundary::Capability<GasState>::value)
        if (f >= s.nInternalFaces && s.gasBoundaryProgram.faces
            && s.gasBoundaryProgram.faces[f].function[ugkp::boundary::Temperature] >= 0)
            printf("BOUNDARY_FLUX_INPUT %d %.17g %.17g %.17g %.17g %.17g %.17g\n",
                f, double(dt), double(s.riemannBoundaryT[f]), double(s.riemannBoundaryP[f]),
                double(s.riemannBoundaryUx[f]), double(s.riemannBoundaryUy[f]), double(s.riemannBoundaryUz[f]));
#endif
    (void)dt;
    GPU_OPERATOR_REAL* wallHeat = nullptr;
    if constexpr (HasBoundaryHeatPower<GasState>::value)
    {
        if (f >= s.nInternalFaces)
        {
            auto& power = s.boundaryHeatPower[f - s.nInternalFaces];
            power = GPU_OPERATOR_R(0.0);
            if (s.boundaryShear) s.boundaryShear[f-s.nInternalFaces]=0;
            if (usesExplicitWallHeat(s, f)) wallHeat = &power;
        }
    }
    // Keep the five outputs local until the face has been evaluated. All
    // exits, including empty faces, initialise the same five components.
    GPU_OPERATOR_REAL mass,x,y,z,energy;
    const bool ok=computeRiemannGasFaceFluxDevice<IncludeTurbulence,Mode>(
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
    if constexpr (HasBoundaryHeatPower<GasState>::value && ugkwp::GasStateTraits<GasState>::speciesCount==1)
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

template<class GasState>
__global__ void enforcePeriodicGasFluxAntisymmetryKernel(GasState* sp, const bool nativeRefinement=false)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if(f<s.nInternalFaces || f>=s.nFaces)return;
    if(!s.facePeriodicPair)
    {
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return;
    }
    const int pair=s.facePeriodicPair[f];
    if(pair<0)return;
    if(pair>=s.nFaces)
    {
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return;
    }
    if (f > pair)
    {
        return;
    }

    const GPU_OPERATOR_REAL originalMassF=s.gasPhiRho[f],originalMassPair=s.gasPhiRho[pair];
    const GPU_OPERATOR_REAL rho = GPU_OPERATOR_R(0.5)*(originalMassF - originalMassPair);
    const GPU_OPERATOR_REAL rhoUx = GPU_OPERATOR_R(0.5)*(s.gasPhiRhoUx[f] - s.gasPhiRhoUx[pair]);
    const GPU_OPERATOR_REAL rhoUy = GPU_OPERATOR_R(0.5)*(s.gasPhiRhoUy[f] - s.gasPhiRhoUy[pair]);
    const GPU_OPERATOR_REAL rhoUz = GPU_OPERATOR_R(0.5)*(s.gasPhiRhoUz[f] - s.gasPhiRhoUz[pair]);
    const GPU_OPERATOR_REAL rhoE = GPU_OPERATOR_R(0.5)*(s.gasPhiRhoE[f] - s.gasPhiRhoE[pair]);
    if((!ugkwp::gasFinite(rho)||!ugkwp::gasFinite(rhoUx)||!ugkwp::gasFinite(rhoUy)
        ||!ugkwp::gasFinite(rhoUz)||!ugkwp::gasFinite(rhoE)))
    {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
        ugkwp::gasRecordFaceFailure(s,pair,ugkwp::GasTransportCode::NonFiniteState);
        return;
    }
    if(nativeRefinement)
    {
        s.gasPhiRho[f]=rho;s.gasPhiRhoUx[f]=rhoUx;s.gasPhiRhoUy[f]=rhoUy;s.gasPhiRhoUz[f]=rhoUz;s.gasPhiRhoE[f]=rhoE;
        s.gasPhiRho[pair]=-rho;s.gasPhiRhoUx[pair]=-rhoUx;s.gasPhiRhoUy[pair]=-rhoUy;s.gasPhiRhoUz[pair]=-rhoUz;s.gasPhiRhoE[pair]=-rhoE;
    }
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 0)
    {
        if (ugkwp::mixtureGasActive(s))
        {
            constexpr int Ns=ugkwp::GasStateTraits<GasState>::speciesCount;
            constexpr GPU_OPERATOR_REAL eps=std::numeric_limits<GPU_OPERATOR_REAL>::epsilon();
            GPU_OPERATOR_REAL value[Ns],sumF=0,sumPair=0,magF=0,magPair=0,sum=0,mag=0;
            bool valid=ugkwp::gasFinite(originalMassF)&&ugkwp::gasFinite(originalMassPair);
            for(int k=0;k<Ns;++k)
            {
                const auto* flux=s.gasSpecies.flux+k*s.nFaces;
                if((!ugkwp::gasFinite(flux[f])||!ugkwp::gasFinite(flux[pair])))
                {
                    ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
                    ugkwp::gasRecordFaceFailure(s,pair,ugkwp::GasTransportCode::NonFiniteState);
                    return;
                }
                valid=valid&&ugkwp::gasFinite(flux[f])&&ugkwp::gasFinite(flux[pair]);
                sumF+=flux[f];sumPair+=flux[pair];magF+=fabs(flux[f]);magPair+=fabs(flux[pair]);
                value[k]=GPU_OPERATOR_R(.5)*(flux[f]-flux[pair]);
                if(!ugkwp::gasFinite(value[k]))
                {
                    if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState))asm("trap;");
                    ugkwp::gasRecordFaceFailure(s,pair,ugkwp::GasTransportCode::NonFiniteState);
                    return;
                }
                sum+=value[k];mag+=fabs(value[k]);
            }
            const GPU_OPERATOR_REAL boundF=GPU_OPERATOR_R(8*Ns)*eps*fmax(fabs(originalMassF),magF);
            const GPU_OPERATOR_REAL boundPair=GPU_OPERATOR_R(8*Ns)*eps*fmax(fabs(originalMassPair),magPair);
            const GPU_OPERATOR_REAL finalBound=GPU_OPERATOR_R(8*Ns)*eps*fmax(fabs(rho),mag);
            if(nativeRefinement)valid=valid&&fabs(sumF-originalMassF)<=boundF&&fabs(sumPair-originalMassPair)<=boundPair;
            else
            valid=valid&&ugkwp::gasFinite(sumF)&&ugkwp::gasFinite(sumPair)
                &&ugkwp::gasFinite(magF)&&ugkwp::gasFinite(magPair)
                &&ugkwp::gasFinite(sum)&&ugkwp::gasFinite(mag)
                &&ugkwp::gasFinite(boundF)&&ugkwp::gasFinite(boundPair)&&ugkwp::gasFinite(finalBound)
                &&fabs(sumF-originalMassF)<=boundF&&fabs(sumPair-originalMassPair)<=boundPair;


            if(valid&&fabs(sum-rho)>finalBound)
            {
                const GPU_OPERATOR_REAL allowance=GPU_OPERATOR_R(.5)*(boundF+boundPair)+finalBound;
                valid=(nativeRefinement || ugkwp::gasFinite(allowance))&&fabs(sum-rho)<=allowance;


                int carrier=Ns-1;
                for(int k=0;k<Ns;++k)if(fabs(value[k])>fabs(value[carrier]))carrier=k;
                GPU_OPERATOR_REAL rest=0;
                for(int k=0;k<Ns;++k)if(k!=carrier)rest+=value[k];
                const GPU_OPERATOR_REAL replacement=rho-rest;
                const int donor=replacement>0?s.faceOwner[f]:s.faceOwner[pair];
                const bool legal=replacement==0 || (donor>=0&&donor<s.nCells
                    &&s.gasSpecies.rho[carrier*s.nCells+donor]>0);
                valid=valid&&legal&&ugkwp::gasFinite(replacement)&&fabs(replacement-value[carrier])<=allowance;
                if(valid)value[carrier]=replacement;
            }


            valid=valid&&ugkwp::gasFinite(sumF)&&ugkwp::gasFinite(sumPair)
                &&ugkwp::gasFinite(sum)&&ugkwp::gasFinite(magF)
                &&ugkwp::gasFinite(magPair)&&ugkwp::gasFinite(mag);
            if(!valid)
            {
                using namespace ugkp::diagnostics;
                recordWarning(s.diagnostics,makeRecord(Code::ConservationResidual,2671,31,0,
                    EntityKind::Face,f,-1,sum,rho,sum,Quantity::Conservation));
            }
            for(int k=0;k<Ns;++k)
            {
                auto* flux=s.gasSpecies.flux+k*s.nFaces;
                flux[f]=value[k];flux[pair]=-value[k];
            }
        }
    }
    if(!nativeRefinement)
    {
        s.gasPhiRho[f] = rho;
        s.gasPhiRhoUx[f] = rhoUx;
        s.gasPhiRhoUy[f] = rhoUy;
        s.gasPhiRhoUz[f] = rhoUz;
        s.gasPhiRhoE[f] = rhoE;
        s.gasPhiRho[pair] = -rho;
        s.gasPhiRhoUx[pair] = -rhoUx;
        s.gasPhiRhoUy[pair] = -rhoUy;
        s.gasPhiRhoUz[pair] = -rhoUz;
        s.gasPhiRhoE[pair] = -rhoE;
    }
}

#pragma once
#include "GpuOperatorContract.cuh"
#include "gasStencilDiagnostics.cuh"
#include "GpuWallEnergySink.cuh"
#include "gasTransport/SpeciesDiffusion.H"
#include "gasTransport/MixtureFaceThermo.H"
#include "gasTransport/GasGeometryValidation.H"
#ifndef GPU_GAS_WALL_EXPOSURE
#define GPU_GAS_WALL_EXPOSURE(s, f, neighbour, kind) GPU_OPERATOR_R(1.0)
#endif
template<bool IncludeTurbulence,ugkwp::FaceThermo Mode=ugkwp::FaceThermo::Resident,bool UpwindInterior=false,class GasState>
__device__ bool computeRiemannGasFaceFluxDevice
(
    const GasState& s,
    const int f,
    GPU_OPERATOR_REAL& massFluxArea,
    GPU_OPERATOR_REAL& momFluxXArea,
    GPU_OPERATOR_REAL& momFluxYArea,
    GPU_OPERATOR_REAL& momFluxZArea,
    GPU_OPERATOR_REAL& energyFluxArea,
    const bool nativeRefinement=false,
    const bool ordinaryInviscid=false,
    GPU_OPERATOR_REAL* const boundaryHeatPower=nullptr
)
{
    bool numericalSuccess=true;
    massFluxArea = GPU_OPERATOR_R(0.0);
    momFluxXArea = GPU_OPERATOR_R(0.0);
    momFluxYArea = GPU_OPERATOR_R(0.0);
    momFluxZArea = GPU_OPERATOR_R(0.0);
    energyFluxArea = GPU_OPERATOR_R(0.0);

    if (f < 0 || f >= s.nFaces)
    {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage,2602,26,ugkp::diagnostics::Quantity::Index);
        return false;
    }
    if (!s.faceOwner || (UpwindInterior ? !s.faceNeighbour : !gasCoupledFaceStorageAvailable(s,f)))
    {
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return false;
    }
    const int own = s.faceOwner[f];
    if (own < 0 || own >= s.nCells)
    {
        using namespace ugkp::diagnostics;
        if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::InvalidIndex,10040,26,0,EntityKind::Face,f,-1,own,0,0,Quantity::Index));
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return false;
    }

    const int nei = UpwindInterior ? s.faceNeighbour[f] : coupledFaceNeighbour(s,f);
    if(nei>=s.nCells || (nei<0 && (UpwindInterior || !s.riemannBoundaryKind)))
    {
        using namespace ugkp::diagnostics;
        if((UpwindInterior || nei>=s.nCells) && s.diagnostics)
            recordFatal(s.diagnostics,makeRecord(Code::InvalidIndex,10041,26,0,EntityKind::Face,f,-1,nei,0,0,Quantity::Index));
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return false;
    }
    const int reconstruction=UpwindInterior?0:s.gasReconstruction;
    const bool paired=UpwindInterior || nei>=0;
    const int boundaryKind = paired ? 0 : s.riemannBoundaryKind[f];
    if(!paired && (boundaryKind==1 || boundaryKind==2) && s.riemannBoundaryTFix[f]
        && !gasProducerScalarValid(s,own,s.riemannBoundaryT[f],30030,true))return false;
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 0)
    {
        if (ugkwp::faceMixture<Mode>(s))
        {
            if(!s.gasSpecies.flux){ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return false;}
            if (!s.gasSpecies.faceStatus) { asm("trap;"); return false; }
            if (!s.gasSpecies.cellStatus)
            {
                ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);
                return false;
            }
            if (s.gasSpecies.cellStatus[own]!=0 || (paired && s.gasSpecies.cellStatus[nei]!=0))
            { gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);return false; }

        }
    }

    if constexpr(!UpwindInterior && ugkwp::GasBoundaryLayerCapability<GasState>::value)
    {
        const int slot=ugkwp::gasBoundaryLayerFaceSlot(s,f);
        if(slot>=0&&!ordinaryInviscid)
        {
            const auto& wall=s.gasBoundaryLayer;
            if(slot>=wall.count)
            {
                if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
                return false;
            }
            if(boundaryKind==3 || boundaryKind==4)
            {
                if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
                return false;
            }
            const bool storage=wall.exchange;
            const bool ready=storage && wall.exchange[slot].ready;
            if(!ready)
            {if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");return false;}
            if(nativeRefinement && boundaryKind!=2)
            {if(!gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidGeometry))asm("trap;");return false;}
            const auto& exchange=wall.exchange[slot];
            bool wallNumerical=true;
            if(!finiteDevice(exchange.mass))
            {ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);return false;}
            massFluxArea=exchange.mass;
            {
                momFluxXArea=exchange.momentumX;momFluxYArea=exchange.momentumY;momFluxZArea=exchange.momentumZ;
                energyFluxArea=exchange.energy;

                bool localAvailable=false;
                const GasPrimDevice local=reconstructGasCellToFace<Mode,UpwindInterior>(s,own,f,nativeRefinement,&localAvailable);
                if(!localAvailable){if(!nativeRefinement)ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return false;}
                GPU_OPERATOR_REAL meshNormal=GPU_OPERATOR_R(0.0);
                if(!finiteDevice(exchange.matchingPressure)
                    || !finiteDevice(local.p)
                    || ugkwp::gasFaceFailure(s,f)!=0)
                {const bool recorded=gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);
                    if(!recorded)asm("trap;");return false;}
                if(!gasBoundaryMeshNormalSpeed(s,f,meshNormal,nativeRefinement))return false;
                const GPU_OPERATOR_REAL pressureCorrection=local.p-exchange.matchingPressure;
                momFluxXArea+=pressureCorrection*s.Sfx[f];
                momFluxYArea+=pressureCorrection*s.Sfy[f];
                momFluxZArea+=pressureCorrection*s.Sfz[f];
                energyFluxArea+=pressureCorrection*s.magSf[f]*meshNormal;
                if(!finiteDevice(momFluxXArea) || !finiteDevice(momFluxYArea)
                    || !finiteDevice(momFluxZArea) || !finiteDevice(energyFluxArea))
                {const bool recorded=ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
                    if(!recorded)asm("trap;");return false;}
                if constexpr(ugkwp::GasStateTraits<GasState>::speciesCount>0)
                    if(ugkwp::faceMixture<Mode>(s))
                    {
                        if(!wall.speciesFlux||!s.gasSpecies.flux)
                        {ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return false;}
                        for(int species=0;species<ugkwp::GasStateTraits<GasState>::speciesCount;++species)
                            s.gasSpecies.flux[species*s.nFaces+f]=wall.speciesFlux[species*wall.count+slot];
                    }
            }
            return wallNumerical;
        }
    }
    GPU_OPERATOR_GEOMETRY mappedNeiCx = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_GEOMETRY mappedNeiCy = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_GEOMETRY mappedNeiCz = GPU_OPERATOR_R(0.0);
    if (paired)
    {
        periodicMappedCellCentre<UpwindInterior>
        (
            s, f, nei, mappedNeiCx, mappedNeiCy, mappedNeiCz
        );
    }
    const GPU_OPERATOR_REAL area = clampMin(s.magSf[f], OfSmall);
    const GPU_OPERATOR_REAL nx = s.Sfx[f]/area;
    const GPU_OPERATOR_REAL ny = s.Sfy[f]/area;
    const GPU_OPERATOR_REAL nz = s.Sfz[f]/area;
    ugkwp::GasFaceFrame<GPU_OPERATOR_REAL> meshFrame;
    const bool moving=ugkwp::gasMovingGeometry(s);
    if constexpr (ugkwp::GasGeometryCapability<GasState>::value)
        if(moving)
        {
            bool frameEvaluated=false;
            if(!ugkwp::gasGeometryFaceFrame(s,f,s.gasGeometry.interval,meshFrame,&frameEvaluated))
            {
                numericalSuccess=false;
                if(!gasRecordEvaluatedFaceFailure(s,f,frameEvaluated?ugkwp::GasTransportCode::InvalidGeometry:ugkwp::GasTransportCode::InvalidStorage)
                    && (nativeRefinement || !frameEvaluated))asm("trap;");
                return false;
            }
            if(ugkwp::gasFaceFailure(s,f)!=0 || ugkwp::gasCellFailure(s,own)!=0
                || (paired && ugkwp::gasCellFailure(s,nei)!=0))
            {
                numericalSuccess=false;
                if((nativeRefinement || ugkwp::gasFaceFailure(s,f)==0)
                    && !gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics)
                    && nativeRefinement)asm("trap;");
                return false;
            }

        }
    if(boundaryKind==3 || boundaryKind==4)
    {
        if(moving && meshFrame.meshVolumeRate!=GPU_OPERATOR_R(0.0))
            if(!gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidGeometry))asm("trap;");
        return false;
    }

    constexpr int faceSpeciesCount=ugkwp::GasStateTraits<GasState>::speciesCount;
    GPU_OPERATOR_REAL speciesFlux[faceSpeciesCount>0?faceSpeciesCount:1]{};
    int massCarrier=faceSpeciesCount-1;
    GPU_OPERATOR_REAL leftY[faceSpeciesCount>0?faceSpeciesCount:1];
    GPU_OPERATOR_REAL rightY[faceSpeciesCount>0?faceSpeciesCount:1];
    GPU_OPERATOR_REAL leftGasConstant=GPU_OPERATOR_R(0.0),rightGasConstant=GPU_OPERATOR_R(0.0);
    bool leftReconstructionEvaluated=false,rightReconstructionEvaluated=false;
    GasPrimDevice left = reconstructGasCellToFace<Mode,UpwindInterior>(s,own,f,nativeRefinement,
        &leftReconstructionEvaluated,leftY,&leftGasConstant);
    if(ugkp::diagnostics::hasFatal(s.diagnostics))return false;
    GasPrimDevice right = left;

    GPU_OPERATOR_REAL massFlux = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL momentumFluxX = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL momentumFluxY = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL momentumFluxZ = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL energyFlux = GPU_OPERATOR_R(0.0);

    if (boundaryKind == 1)
    {
        right = riemannFacePrimitiveForGradient(s, own, f);

        momentumFluxX = left.p*nx;
        momentumFluxY = left.p*ny;
        momentumFluxZ = left.p*nz;
        if(moving)energyFlux=left.p*(meshFrame.wx*nx+meshFrame.wy*ny+meshFrame.wz*nz);
    }
    else if (boundaryKind == 2)
    {
        right = riemannFacePrimitiveForGradient(s, own, f);
        const GPU_OPERATOR_REAL wallUx = right.ux;
        const GPU_OPERATOR_REAL wallUy = right.uy;
        const GPU_OPERATOR_REAL wallUz = right.uz;
        momentumFluxX = left.p*nx;
        momentumFluxY = left.p*ny;
        momentumFluxZ = left.p*nz;
        energyFlux =
            momentumFluxX*wallUx
          + momentumFluxY*wallUy
          + momentumFluxZ*wallUz;
        if(moving)energyFlux=left.p*(meshFrame.wx*nx+meshFrame.wy*ny+meshFrame.wz*nz);
    }
    else
    {

        right = paired
          ? reconstructGasCellToFace<Mode,UpwindInterior>(s,nei,f,nativeRefinement,&rightReconstructionEvaluated,rightY,&rightGasConstant)
          : (ugkwp::faceMixture<Mode>(s) && reconstruction==1)
            ? left : riemannExteriorStateForFace(s, f, left,nativeRefinement);
        if(ugkp::diagnostics::hasFatal(s.diagnostics))return false;
        if (reconstruction == 1 && paired && !ugkwp::faceMixture<Mode>(s))
        {
            const ugkpriemann::Primitive ownerCentre
            {
                GPU_OPERATOR_REAL(s.rho[own]), s.Ux[own], s.Uy[own], s.Uz[own], s.p[own]
            };
            const ugkpriemann::Primitive neighbourCentre
            {
                GPU_OPERATOR_REAL(s.rho[nei]), s.Ux[nei], s.Uy[nei], s.Uz[nei], s.p[nei]
            };
            const ugkpriemann::RoeAverage roe =
                ugkpriemann::makeRoeAverage
                (
                    ownerCentre,
                    neighbourCentre,
                    nx,
                    ny,
                    nz,
                    s.gammaGas
                );
            if (roe.valid)
            {
                ugkpcharacteristic::Increment leftIncrement
                {
                    left.rho - ownerCentre.rho,
                    left.ux - ownerCentre.ux,
                    left.uy - ownerCentre.uy,
                    left.uz - ownerCentre.uz,
                    left.p - ownerCentre.p
                };
                ugkpcharacteristic::Increment rightIncrement
                {
                    right.rho - neighbourCentre.rho,
                    right.ux - neighbourCentre.ux,
                    right.uy - neighbourCentre.uy,
                    right.uz - neighbourCentre.uz,
                    right.p - neighbourCentre.p
                };
                const ugkpcharacteristic::Increment centreDifference
                {
                    neighbourCentre.rho - ownerCentre.rho,
                    neighbourCentre.ux - ownerCentre.ux,
                    neighbourCentre.uy - ownerCentre.uy,
                    neighbourCentre.uz - ownerCentre.uz,
                    neighbourCentre.p - ownerCentre.p
                };
                ugkpcharacteristic::Failure characteristicFailure;
                ugkpcharacteristic::limitFacePair
                (
                    leftIncrement,
                    rightIncrement,
                    centreDifference,
                    nx,
                    ny,
                    nz,
                    roe.density,
                    roe.soundSpeed,
                    s.faceWeight[f], &characteristicFailure
                );
                if(characteristicFailure.failed)
                {
                    using namespace ugkp::diagnostics;
                    const auto code=characteristicFailure.zeroDenominator?Code::ZeroDenominator:
                        (::isfinite(characteristicFailure.value)?Code::InvalidPhysicalState:Code::NonFinite);
                    recordFatal(s.diagnostics,makeRecord(code,30401,26,0,EntityKind::Face,f,
                        characteristicFailure.component,characteristicFailure.value,0,0,Quantity::LinearSystem));
                    return false;
                }
                left = makeGasPrimDevice
                (
                    ownerCentre.rho + leftIncrement.rho,
                    ownerCentre.ux + leftIncrement.ux,
                    ownerCentre.uy + leftIncrement.uy,
                    ownerCentre.uz + leftIncrement.uz,
                    ownerCentre.p + leftIncrement.p,
                    s.Rgas,
                    s.rhoMin,
                    s.TgasMin
                );
                right = makeGasPrimDevice
                (
                    neighbourCentre.rho + rightIncrement.rho,
                    neighbourCentre.ux + rightIncrement.ux,
                    neighbourCentre.uy + rightIncrement.uy,
                    neighbourCentre.uz + rightIncrement.uz,
                    neighbourCentre.p + rightIncrement.p,
                    s.Rgas,
                    s.rhoMin,
                    s.TgasMin
                );
            }
        }
        ugkpriemann::Primitive leftRiemann
        {
            left.rho, left.ux, left.uy, left.uz, left.p
        };
        ugkpriemann::Primitive rightRiemann
        {
            right.rho, right.ux, right.uy, right.uz, right.p
        };
        ugkpriemann::Scheme scheme;
        if (!ugkpriemann::schemeFromCreateCode(s.gasFluxScheme, scheme))
        {
            using namespace ugkp::diagnostics;
            recordFatal(s.diagnostics,makeRecord(Code::MissingOperator,2606,26,0,
                EntityKind::Face,f,-1,s.gasFluxScheme));
            ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::UnsupportedConfiguration);
            return false;
        }
        GPU_OPERATOR_REAL hllcAdcOmega = GPU_OPERATOR_R(1.0);
        if (scheme == ugkpriemann::Scheme::HLLC_ADC && !ugkwp::faceMixture<Mode>(s))
        {
            hllcAdcOmega = clampRange
            (
                finiteOr(s.gasHllcAdcSensor[own], GPU_OPERATOR_R(0.0)),
                GPU_OPERATOR_R(0.0),
                GPU_OPERATOR_R(1.0)
            );
            if (paired)
            {
                hllcAdcOmega = fmin
                (
                    hllcAdcOmega,
                    clampRange
                    (
                        finiteOr(s.gasHllcAdcSensor[nei], GPU_OPERATOR_R(0.0)),
                        GPU_OPERATOR_R(0.0),
                        GPU_OPERATOR_R(1.0)
                    )
                );
            }
        }
        ugkpriemann::FluxResult result;
        bool mixtureEvaluated = false;
        if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 0)
        {
            if (ugkwp::faceMixture<Mode>(s))
            {
                if(!ugkwp::mixtureGasFluxImplemented(s.gasFluxScheme)
                    || (reconstruction!=0 && reconstruction!=1))
                {
                    using namespace ugkp::diagnostics;
                    recordFatal(s.diagnostics,makeRecord(Code::MissingOperator,10042,26,0,
                        EntityKind::Face,f,s.gasFluxScheme,reconstruction));
                    ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::UnsupportedConfiguration);
                    return false;
                }

                if(reconstruction==1 && (!leftReconstructionEvaluated
                    || (paired && !rightReconstructionEvaluated)))
                {ugkwp::gasRecordFaceFailure(s,f,!nativeRefinement?ugkwp::GasTransportCode::InvalidStorage:ugkwp::GasTransportCode::InvalidThermodynamics);return false;}

                ugkpriemann::Conservative leftConserved
                {{GPU_OPERATOR_REAL(s.rho[own]),GPU_OPERATOR_REAL(s.rhoUx[own]),GPU_OPERATOR_REAL(s.rhoUy[own]),GPU_OPERATOR_REAL(s.rhoUz[own]),GPU_OPERATOR_REAL(s.rhoE[own])}};
                constexpr int Ns=ugkwp::GasStateTraits<GasState>::speciesCount;
                GPU_OPERATOR_REAL leftSpecies[Ns],rightSpecies[Ns];
                for(int k=0;k<Ns;++k)leftSpecies[k]=s.gasSpecies.rho[k*s.nCells+own];
                GPU_OPERATOR_REAL leftSound=s.gasSpecies.soundSpeed[own];
                GPU_OPERATOR_REAL rightSound=s.gasSpecies.soundSpeed[paired?nei:own];
                ugkpriemann::Conservative rightConserved{};
                if(paired)
                {
                    rightConserved=ugkpriemann::Conservative{{GPU_OPERATOR_REAL(s.rho[nei]),GPU_OPERATOR_REAL(s.rhoUx[nei]),GPU_OPERATOR_REAL(s.rhoUy[nei]),GPU_OPERATOR_REAL(s.rhoUz[nei]),GPU_OPERATOR_REAL(s.rhoE[nei])}};
                    for(int k=0;k<Ns;++k)rightSpecies[k]=s.gasSpecies.rho[k*s.nCells+nei];
                }
                else
                {
                    if(s.gasSpecies.faceStatus[f]!=0){return false;}
                    GPU_OPERATOR_REAL boundaryY[Ns];
                    if(reconstruction==1)
                    {
                        for(int k=0;k<Ns;++k)boundaryY[k]=leftY[k];
                        right=riemannBoundaryState(s,f,left,boundaryY,nativeRefinement);
                        if(ugkp::diagnostics::hasFatal(s.diagnostics))return false;
                        rightRiemann={right.rho,right.ux,right.uy,right.uz,right.p};
                    }
                    else for(int k=0;k<Ns;++k)boundaryY[k]=s.gasSpecies.rho[k*s.nCells+own]/s.rho[own];
                    if(s.gasSpecies.faceStatus[f]!=0){return false;}
                    for(int k=0;k<Ns;++k)rightSpecies[k]=right.rho*
                        (s.gasSpecies.compositionBoundaryFixed[f]!=0?s.gasSpecies.boundaryMassFraction[k*s.nFaces+f]
                            :boundaryY[k]);
                    const GPU_OPERATOR_REAL R=ugkwp::mixtureGasConstant(rightSpecies,s.gasSpecies.thermo);
                    GPU_OPERATOR_REAL mixtureEnergy,capacity;bool thermoEvaluated=false;
                    const auto caloric=ugkwp::evaluateMixtureFaceEnergy(rightSpecies,rightSpecies,right.T,
                        s.gasSpecies.thermo,mixtureEnergy,capacity,nativeRefinement,&thermoEvaluated);
                    if(caloric!=ugkwp::ThermoStatus::Success){gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);return false;}
                    if(!thermoEvaluated){ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return false;}
                    const GPU_OPERATOR_REAL cv=capacity/right.rho;
                    rightSound=sqrt((cv+R)/cv*R*right.T);
                    rightConserved=ugkpriemann::Conservative{{right.rho,right.rho*right.ux,right.rho*right.uy,right.rho*right.uz,
                        mixtureEnergy
                        +GPU_OPERATOR_R(0.5)*right.rho*(right.ux*right.ux+right.uy*right.uy+right.uz*right.uz)}};
                }
                if(reconstruction==1)
                {
                    for(int k=0;k<Ns;++k)leftSpecies[k]=left.rho*leftY[k];
                    GPU_OPERATOR_REAL leftEnergy,cv;bool leftThermoEvaluated=false;
                    const auto leftCaloric=ugkwp::evaluateMixtureFaceEnergy(leftSpecies,leftY,left.T,
                        s.gasSpecies.thermo,leftEnergy,cv,nativeRefinement,&leftThermoEvaluated);
                    if(leftCaloric!=ugkwp::ThermoStatus::Success){gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);return false;}
                    if(!leftThermoEvaluated){ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return false;}
                    leftConserved=ugkpriemann::Conservative{{left.rho,left.rho*left.ux,left.rho*left.uy,left.rho*left.uz,
                        leftEnergy
                        +GPU_OPERATOR_R(0.5)*left.rho*(left.ux*left.ux+left.uy*left.uy+left.uz*left.uz)}};
                    leftSound=sqrt((cv+leftGasConstant)/cv*leftGasConstant*left.T);
                    if(paired)
                    {
                        for(int k=0;k<Ns;++k)rightSpecies[k]=right.rho*rightY[k];
                        GPU_OPERATOR_REAL rightEnergy,cvright;bool rightThermoEvaluated=false;
                        const auto rightCaloric=ugkwp::evaluateMixtureFaceEnergy(rightSpecies,rightY,right.T,
                            s.gasSpecies.thermo,rightEnergy,cvright,nativeRefinement,&rightThermoEvaluated);
                        if(rightCaloric!=ugkwp::ThermoStatus::Success){gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);return false;}
                        if(!rightThermoEvaluated){ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return false;}
                        rightConserved=ugkpriemann::Conservative{{right.rho,right.rho*right.ux,right.rho*right.uy,right.rho*right.uz,
                            rightEnergy
                            +GPU_OPERATOR_R(0.5)*right.rho*(right.ux*right.ux+right.uy*right.uy+right.uz*right.uz)}};
                        rightSound=sqrt((cvright+rightGasConstant)/cvright*rightGasConstant*right.T);
                    }
                    leftRiemann={left.rho,left.ux,left.uy,left.uz,left.p};
                    rightRiemann={right.rho,right.ux,right.uy,right.uz,right.p};
                }
                if(moving)
                {
                    const bool leftShift=ugkwp::shiftGasStateToFaceFrame(leftRiemann,leftConserved,meshFrame,leftRiemann,leftConserved);
                    const bool rightShift=(!nativeRefinement || leftShift)
                        &&ugkwp::shiftGasStateToFaceFrame(rightRiemann,rightConserved,meshFrame,rightRiemann,rightConserved);
                    if(!leftShift || !rightShift)
                    {gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidGeometry);return false;}
                }
                if(s.gasFluxScheme==4)
                    result=ugkpriemann::hllcFluxUnitNormal
                    (leftRiemann,leftConserved,leftSound,rightRiemann,rightConserved,rightSound,nx,ny,nz);
                else if(s.gasFluxScheme==8)
                    result=ugkpriemann::slau2FluxUnitNormal
                    (leftRiemann,leftConserved,leftSound,rightRiemann,rightConserved,rightSound,nx,ny,nz);
                else if(s.gasFluxScheme==2)
                    result=ugkpriemann::hllKurganovFluxUnitNormal
                    (leftRiemann,leftConserved,leftSound,rightRiemann,rightConserved,rightSound,nx,ny,nz,false);
                else
                    result=ugkpriemann::rusanovTadmorFluxUnitNormal
                    (leftRiemann,leftConserved,leftSound,rightRiemann,rightConserved,rightSound,nx,ny,nz,false);
                if(!result.valid)
                {
                    using namespace ugkp::diagnostics;
                    int component=-1;double value=result.maxSignalSpeed;
                    for(int k=0;k<5;++k)if(!finiteDevice(result.flux[k])){component=k;value=result.flux[k];break;}
                    if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::NonFinite,2601,26,0,EntityKind::Face,f,component,value));
                    ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
                    return false;
                }
                const GPU_OPERATOR_REAL unLeft=leftRiemann.ux*nx+leftRiemann.uy*ny+leftRiemann.uz*nz;
                const GPU_OPERATOR_REAL unRight=rightRiemann.ux*nx+rightRiemann.uy*ny+rightRiemann.uz*nz;
                const bool upwindSpecies=result.evaluatedScheme==ugkpriemann::Scheme::HLLC
                    || result.evaluatedScheme==ugkpriemann::Scheme::SLAU2;
                if constexpr(Ns>1)
                {
                    GPU_OPERATOR_REAL largest=GPU_OPERATOR_R(-1);
                    for(int k=0;k<Ns;++k)
                    {
                        const auto l=leftSpecies[k],r=rightSpecies[k];
                        const bool fromLeft=result.flux[0]>=GPU_OPERATOR_R(0);
                        const auto donor=fromLeft?l:r;
                        const auto weight=upwindSpecies?donor:l+r;
                        if(weight>largest){largest=weight;massCarrier=k;}
                        speciesFlux[k]=area*(upwindSpecies
                            ?result.flux[0]*(donor/(fromLeft?leftRiemann.rho:rightRiemann.rho))
                            :result.evaluatedScheme==ugkpriemann::Scheme::HllKurganov
                                ?ugkpriemann::hllConservativeComponentFlux(unLeft*l,unRight*r,l,r,unLeft,unRight,leftSound,rightSound)
                                :ugkpriemann::rusanovConservativeComponentFlux(unLeft*l,unRight*r,l,r,result.maxSignalSpeed));
                    }
                }
                if(moving && !ugkwp::restoreGasFluxFromFaceFrame(result,meshFrame,result))
                {gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidGeometry);return false;}
                mixtureEvaluated=true;
            }
        }
        if(moving && !mixtureEvaluated)
        {
            auto leftConserved=ugkpriemann::conservative(leftRiemann,s.gammaGas);
            auto rightConserved=ugkpriemann::conservative(rightRiemann,s.gammaGas);
            const bool leftShift=ugkwp::shiftGasStateToFaceFrame(leftRiemann,leftConserved,meshFrame,leftRiemann,leftConserved);
            const bool rightShift=(!nativeRefinement || leftShift)
                &&ugkwp::shiftGasStateToFaceFrame(rightRiemann,rightConserved,meshFrame,rightRiemann,rightConserved);
            if(!leftShift || !rightShift)
            {
                numericalSuccess=false;
                if(!gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidGeometry) && nativeRefinement)asm("trap;");
                return false;
            }
        }
        if (mixtureEvaluated) {}
        else if (scheme == ugkpriemann::Scheme::SLAU2_2)
        {
            const int gradientNeighbour = paired ? nei : own;
            result = ugkpriemann::slau22FluxUnitNormal
            (
                leftRiemann,
                rightRiemann,
                ugkpriemann::DensityGradient
                {
                    GPU_OPERATOR_REAL(s.gradRhoX[own]),
                    GPU_OPERATOR_REAL(s.gradRhoY[own]),
                    GPU_OPERATOR_REAL(s.gradRhoZ[own])
                },
                ugkpriemann::DensityGradient
                {
                    GPU_OPERATOR_REAL(s.gradRhoX[gradientNeighbour]),
                    GPU_OPERATOR_REAL(s.gradRhoY[gradientNeighbour]),
                    GPU_OPERATOR_REAL(s.gradRhoZ[gradientNeighbour])
                },
                nx,
                ny,
                nz,
                s.gammaGas,
                s.rhoMin,
                s.rhoMin*s.Rgas*s.TgasMin
            );
        }
        else
        {
            result = ugkpriemann::fluxUnitArea
            (
                leftRiemann,
                rightRiemann,
                nx,
                ny,
                nz,
                s.gammaGas,
                scheme,
                s.rhoMin,
                s.rhoMin*s.Rgas*s.TgasMin,
                hllcAdcOmega,nativeRefinement
            );
        }
        if (!result.valid)
        {
            using namespace ugkp::diagnostics;
            int component=-1;double value=result.maxSignalSpeed;
            for(int k=0;k<5;++k)if(!finiteDevice(result.flux[k])){component=k;value=result.flux[k];break;}
            if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::NonFinite,
                10043,26,0,EntityKind::Face,f,component,value));
            ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
            return false;
        }
        if(moving && !mixtureEvaluated && !ugkwp::restoreGasFluxFromFaceFrame(result,meshFrame,result))
        {
            numericalSuccess=false;
            if(!gasRecordEvaluatedFaceFailure(s,f,ugkwp::GasTransportCode::InvalidGeometry) && nativeRefinement)asm("trap;");
            return false;
        }
        massFlux = result.flux[0];
        momentumFluxX = result.flux[1];
        momentumFluxY = result.flux[2];
        momentumFluxZ = result.flux[3];
        energyFlux = result.flux[4];
        if (reconstruction == 2 && paired && !ugkwp::faceMixture<Mode>(s))
        {

            const GPU_OPERATOR_REAL ownerVelocitySquared =
                s.Ux[own]*s.Ux[own]
              + s.Uy[own]*s.Uy[own]
              + s.Uz[own]*s.Uz[own];
            const GPU_OPERATOR_REAL neighbourVelocitySquared =
                s.Ux[nei]*s.Ux[nei]
              + s.Uy[nei]*s.Uy[nei]
              + s.Uz[nei]*s.Uz[nei];
            const GPU_OPERATOR_REAL ownerThermalEnthalpy = s.gasCp*s.Tgas[own];
            const GPU_OPERATOR_REAL neighbourThermalEnthalpy = s.gasCp*s.Tgas[nei];
            const GPU_OPERATOR_REAL ownerKineticEnergy = GPU_OPERATOR_R(0.5)*ownerVelocitySquared;
            const GPU_OPERATOR_REAL neighbourKineticEnergy =
                GPU_OPERATOR_R(0.5)*neighbourVelocitySquared;
            const ugkpinterpolation::Vector3
                ownerThermalEnthalpyGradient
            {
                s.gasCp*s.gradTX[own],
                s.gasCp*s.gradTY[own],
                s.gasCp*s.gradTZ[own]
            };
            const ugkpinterpolation::Vector3
                neighbourThermalEnthalpyGradient
            {
                s.gasCp*s.gradTX[nei],
                s.gasCp*s.gradTY[nei],
                s.gasCp*s.gradTZ[nei]
            };
            const ugkpinterpolation::Vector3 ownerKineticEnergyGradient
            {
                s.Ux[own]*s.gradUxX[own]
              + s.Uy[own]*s.gradUyX[own]
              + s.Uz[own]*s.gradUzX[own],
                s.Ux[own]*s.gradUxY[own]
              + s.Uy[own]*s.gradUyY[own]
              + s.Uz[own]*s.gradUzY[own],
                s.Ux[own]*s.gradUxZ[own]
              + s.Uy[own]*s.gradUyZ[own]
              + s.Uz[own]*s.gradUzZ[own]
            };
            const ugkpinterpolation::Vector3
                neighbourKineticEnergyGradient
            {
                s.Ux[nei]*s.gradUxX[nei]
              + s.Uy[nei]*s.gradUyX[nei]
              + s.Uz[nei]*s.gradUzX[nei],
                s.Ux[nei]*s.gradUxY[nei]
              + s.Uy[nei]*s.gradUyY[nei]
              + s.Uz[nei]*s.gradUzY[nei],
                s.Ux[nei]*s.gradUxZ[nei]
              + s.Uy[nei]*s.gradUyZ[nei]
              + s.Uz[nei]*s.gradUzZ[nei]
            };
            const ugkpinterpolation::Vector3 centreToCentre
            {
                GPU_OPERATOR_REAL(mappedNeiCx - s.Cx[own]),
                GPU_OPERATOR_REAL(mappedNeiCy - s.Cy[own]),
                GPU_OPERATOR_REAL(mappedNeiCz - s.Cz[own])
            };
            const GPU_OPERATOR_REAL ownerWeight =
                clampRange(s.faceWeight[f], GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
            const GPU_OPERATOR_REAL faceThermalEnthalpy =
                ugkpinterpolation::limitedLinearFaceValue
                (
                    ownerThermalEnthalpy,
                    neighbourThermalEnthalpy,
                    ownerThermalEnthalpyGradient,
                    neighbourThermalEnthalpyGradient,
                    centreToCentre,
                    ownerWeight,
                    massFlux,
                    GPU_OPERATOR_R(1.0)
                );
            const GPU_OPERATOR_REAL faceKineticEnergy =
                ugkpinterpolation::limitedLinearFaceValue
                (
                    ownerKineticEnergy,
                    neighbourKineticEnergy,
                    ownerKineticEnergyGradient,
                    neighbourKineticEnergyGradient,
                    centreToCentre,
                    ownerWeight,
                    massFlux,
                    GPU_OPERATOR_R(1.0)
                );
            const bool ownerIsUpwind = massFlux >= GPU_OPERATOR_R(0.0);
            const auto donorThermalEnthalpy = ownerIsUpwind ? ownerThermalEnthalpy : neighbourThermalEnthalpy;
            const GPU_OPERATOR_REAL upwindSpecificEnergy =
                donorThermalEnthalpy + (ownerIsUpwind ? ownerKineticEnergy : neighbourKineticEnergy);
            const bool monotone=s.gasGradientLimiterT[own]>0 && s.gasGradientLimiterT[nei]>0;
            const GPU_OPERATOR_REAL limitedSpecificEnergy =
                (monotone ? faceThermalEnthalpy : donorThermalEnthalpy) + faceKineticEnergy;
            energyFlux =
                ugkpinterpolation::limitedLinearRiemannEnergyFlux
                (
                    energyFlux,
                    massFlux,
                    upwindSpecificEnergy,
                    limitedSpecificEnergy
                );
        }
    }

    if (!ordinaryInviscid && (boundaryKind != 1 || s.riemannBoundaryTFix[f] != 0))
    {

        GPU_OPERATOR_REAL gradUxX = s.gradUxX[own];
        GPU_OPERATOR_REAL gradUxY = s.gradUxY[own];
        GPU_OPERATOR_REAL gradUxZ = s.gradUxZ[own];
        GPU_OPERATOR_REAL gradUyX = s.gradUyX[own];
        GPU_OPERATOR_REAL gradUyY = s.gradUyY[own];
        GPU_OPERATOR_REAL gradUyZ = s.gradUyZ[own];
        GPU_OPERATOR_REAL gradUzX = s.gradUzX[own];
        GPU_OPERATOR_REAL gradUzY = s.gradUzY[own];
        GPU_OPERATOR_REAL gradUzZ = s.gradUzZ[own];
        GPU_OPERATOR_REAL gradTX = s.gradTX[own];
        GPU_OPERATOR_REAL gradTY = s.gradTY[own];
        GPU_OPERATOR_REAL gradTZ = s.gradTZ[own];
        const ugkptransport::Vector3 unitNormal{nx, ny, nz};
        ugkptransport::Vector3 compactSnGradU
        {
            gradUxX*nx + gradUxY*ny + gradUxZ*nz,
            gradUyX*nx + gradUyY*ny + gradUyZ*nz,
            gradUzX*nx + gradUzY*ny + gradUzZ*nz
        };
        GPU_OPERATOR_REAL normalTemperatureGradient =
            gradTX*nx + gradTY*ny + gradTZ*nz;

        if (paired)
        {
            const GPU_OPERATOR_REAL ownerWeight =
                clampRange(s.faceWeight[f], GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
            const ugkptransport::SnGradGeometry snGradGeometry =
                ugkptransport::makeInternalSnGradGeometry
                (
                    ugkptransport::Vector3T<GPU_OPERATOR_GEOMETRY>
                    {
                        s.Cx[own], s.Cy[own], s.Cz[own]
                    },
                    ugkptransport::Vector3T<GPU_OPERATOR_GEOMETRY>
                    {
                        mappedNeiCx, mappedNeiCy, mappedNeiCz
                    },
                    unitNormal
                );
            const ugkptransport::Vector3 gradUx =
                ugkptransport::linearInterpolate
                (
                    ugkptransport::Vector3
                    {
                        gradUxX, gradUxY, gradUxZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradUxX[nei],
                        s.gradUxY[nei],
                        s.gradUxZ[nei]
                    },
                    ownerWeight
                );
            const ugkptransport::Vector3 gradUy =
                ugkptransport::linearInterpolate
                (
                    ugkptransport::Vector3
                    {
                        gradUyX, gradUyY, gradUyZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradUyX[nei],
                        s.gradUyY[nei],
                        s.gradUyZ[nei]
                    },
                    ownerWeight
                );
            const ugkptransport::Vector3 gradUz =
                ugkptransport::linearInterpolate
                (
                    ugkptransport::Vector3
                    {
                        gradUzX, gradUzY, gradUzZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradUzX[nei],
                        s.gradUzY[nei],
                        s.gradUzZ[nei]
                    },
                    ownerWeight
                );
            compactSnGradU.x =
                ugkptransport::correctedSnGrad
                (
                    s.Ux[own],
                    s.Ux[nei],
                    ugkptransport::Vector3
                    {
                        gradUxX, gradUxY, gradUxZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradUxX[nei],
                        s.gradUxY[nei],
                        s.gradUxZ[nei]
                    },
                    ownerWeight,
                    snGradGeometry
                );
            compactSnGradU.y =
                ugkptransport::correctedSnGrad
                (
                    s.Uy[own],
                    s.Uy[nei],
                    ugkptransport::Vector3
                    {
                        gradUyX, gradUyY, gradUyZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradUyX[nei],
                        s.gradUyY[nei],
                        s.gradUyZ[nei]
                    },
                    ownerWeight,
                    snGradGeometry
                );
            compactSnGradU.z =
                ugkptransport::correctedSnGrad
                (
                    s.Uz[own],
                    s.Uz[nei],
                    ugkptransport::Vector3
                    {
                        gradUzX, gradUzY, gradUzZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradUzX[nei],
                        s.gradUzY[nei],
                        s.gradUzZ[nei]
                    },
                    ownerWeight,
                    snGradGeometry
                );
            normalTemperatureGradient =
                ugkptransport::correctedSnGrad
                (
                    s.Tgas[own],
                    s.Tgas[nei],
                    ugkptransport::Vector3
                    {
                        gradTX, gradTY, gradTZ
                    },
                    ugkptransport::Vector3
                    {
                        s.gradTX[nei],
                        s.gradTY[nei],
                        s.gradTZ[nei]
                    },
                    ownerWeight,
                    snGradGeometry
                );
            gradUxX = gradUx.x;
            gradUxY = gradUx.y;
            gradUxZ = gradUx.z;
            gradUyX = gradUy.x;
            gradUyY = gradUy.y;
            gradUyZ = gradUy.z;
            gradUzX = gradUz.x;
            gradUzY = gradUz.y;
            gradUzZ = gradUz.z;
        }
        else
        {
            const bool velocityFixed = boundaryKind == 2
              || useRiemannBoundaryVelocity(s, f, left);
            const GPU_OPERATOR_REAL boundaryUx = boundaryKind == 2
              ? right.ux : s.riemannBoundaryUx[f];
            const GPU_OPERATOR_REAL boundaryUy = boundaryKind == 2
              ? right.uy : s.riemannBoundaryUy[f];
            const GPU_OPERATOR_REAL boundaryUz = boundaryKind == 2
              ? right.uz : s.riemannBoundaryUz[f];
            const GPU_OPERATOR_REAL currentNormalGradUx =
                gradUxX*nx + gradUxY*ny + gradUxZ*nz;
            const GPU_OPERATOR_REAL currentNormalGradUy =
                gradUyX*nx + gradUyY*ny + gradUyZ*nz;
            const GPU_OPERATOR_REAL currentNormalGradUz =
                gradUzX*nx + gradUzY*ny + gradUzZ*nz;
            const GPU_OPERATOR_REAL targetNormalGradUx = velocityFixed
              ? (boundaryUx - s.Ux[own])*s.deltaCoeffs[f] : GPU_OPERATOR_R(0.0);
            const GPU_OPERATOR_REAL targetNormalGradUy = velocityFixed
              ? (boundaryUy - s.Uy[own])*s.deltaCoeffs[f] : GPU_OPERATOR_R(0.0);
            const GPU_OPERATOR_REAL targetNormalGradUz = velocityFixed
              ? (boundaryUz - s.Uz[own])*s.deltaCoeffs[f] : GPU_OPERATOR_R(0.0);

            gradUxX += nx*(targetNormalGradUx - currentNormalGradUx);
            gradUxY += ny*(targetNormalGradUx - currentNormalGradUx);
            gradUxZ += nz*(targetNormalGradUx - currentNormalGradUx);
            gradUyX += nx*(targetNormalGradUy - currentNormalGradUy);
            gradUyY += ny*(targetNormalGradUy - currentNormalGradUy);
            gradUyZ += nz*(targetNormalGradUy - currentNormalGradUy);
            gradUzX += nx*(targetNormalGradUz - currentNormalGradUz);
            gradUzY += ny*(targetNormalGradUz - currentNormalGradUz);
            gradUzZ += nz*(targetNormalGradUz - currentNormalGradUz);
            compactSnGradU =
                ugkptransport::Vector3
                {
                    targetNormalGradUx,
                    targetNormalGradUy,
                    targetNormalGradUz
                };
            const GPU_OPERATOR_REAL targetNormalGradT =
                s.riemannBoundaryTFix[f] != 0
              ? (s.riemannBoundaryT[f] - s.Tgas[own])
               *s.deltaCoeffs[f]
              : GPU_OPERATOR_R(0.0);
            normalTemperatureGradient = targetNormalGradT;
        }

        const GPU_OPERATOR_REAL rhoFace =
            GPU_OPERATOR_R(0.5)*(left.rho + right.rho);
        GPU_OPERATOR_REAL muTurbulent = GPU_OPERATOR_R(0.0);
        GPU_OPERATOR_REAL kTurbulent = GPU_OPERATOR_R(0.0);
        GPU_OPERATOR_REAL directWallHeatFlux = GPU_OPERATOR_R(0.0);
        int directWallHeatFluxActive = 0;
        if constexpr (IncludeTurbulence)
        {
            bool subgridEvaluated=false;
            gasFaceSubgridTransportProperties<UpwindInterior>
            (
                s,
                f,
                own,
                nei,
                boundaryKind,
                rhoFace,
                muTurbulent,
                kTurbulent,
                directWallHeatFlux,
                directWallHeatFluxActive,nativeRefinement,&subgridEvaluated
            );
            if(!subgridEvaluated)return false;
            if(ugkwp::faceMixture<Mode>(s) && ugkwp::gasFaceFailure(s,f)!=0)
            {return false;}
        }
        const GPU_OPERATOR_REAL muMolecular=ugkwp::gasFaceMolecularViscosity(s,f,own,nei);
        const GPU_OPERATOR_REAL muEffective = boundaryKind == 1
          ? GPU_OPERATOR_R(0.0) : muMolecular + muTurbulent;
        const GPU_OPERATOR_REAL kMolecular=gasFaceMolecularConductivity(s,f,own,nei,muMolecular);
        const GPU_OPERATOR_REAL kEffective = kMolecular + kTurbulent;
        const GPU_OPERATOR_REAL wallThermalAreaFraction =
            GPU_GAS_WALL_EXPOSURE(s, f, nei, boundaryKind);
        if (muEffective > GPU_OPERATOR_R(0.0) || kEffective > GPU_OPERATOR_R(0.0))
        {
            ugkptransport::Vector3 traction =
                ugkptransport::openFoamNewtonianTraction
                (
                    muEffective,
                    unitNormal,
                    compactSnGradU,
                    ugkptransport::Vector3
                    {
                        gradUxX, gradUxY, gradUxZ
                    },
                    ugkptransport::Vector3
                    {
                        gradUyX, gradUyY, gradUyZ
                    },
                    ugkptransport::Vector3
                    {
                        gradUzX, gradUzY, gradUzZ
                    }
                );

            GPU_OPERATOR_REAL faceUx = GPU_OPERATOR_R(0.5)*(left.ux + right.ux);
            GPU_OPERATOR_REAL faceUy = GPU_OPERATOR_R(0.5)*(left.uy + right.uy);
            GPU_OPERATOR_REAL faceUz = GPU_OPERATOR_R(0.5)*(left.uz + right.uz);
            if (paired)
            {
                const GPU_OPERATOR_REAL ownerWeight =
                    clampRange(s.faceWeight[f], GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0));
                faceUx =
                    ownerWeight*left.ux + (GPU_OPERATOR_R(1.0) - ownerWeight)*right.ux;
                faceUy =
                    ownerWeight*left.uy + (GPU_OPERATOR_R(1.0) - ownerWeight)*right.uy;
                faceUz =
                    ownerWeight*left.uz + (GPU_OPERATOR_R(1.0) - ownerWeight)*right.uz;
            }
            if
            (
                boundaryKind == 2
             || (!paired && useRiemannBoundaryVelocity(s, f, left))
            )
            {
                faceUx = right.ux;
                faceUy = right.uy;
                faceUz = right.uz;
            }
            const ugkptransport::Vector3 faceVelocity{faceUx, faceUy, faceUz};
            GPU_OPERATOR_REAL stressWork = ugkptransport::dot(traction, faceVelocity);
            if (paired)
            {
                ugkptransport::limitViscousTransfer<GPU_OPERATOR_REAL>
                (
                    traction, stressWork, normalTemperatureGradient,
                    muEffective, kEffective, s.deltaCoeffs[f], s.TgasMin,
                    s.Tgas[own], s.Tgas[nei], unitNormal,
                    {s.Ux[own], s.Uy[own], s.Uz[own]},
                    {s.Ux[nei], s.Uy[nei], s.Uz[nei]}, faceVelocity
                );
            }
            storeBoundaryShear(s,f,boundaryKind,traction,unitNormal);
            momentumFluxX -= traction.x;
            momentumFluxY -= traction.y;
            momentumFluxZ -= traction.z;
            energyFlux -= stressWork;
            if (boundaryHeatPower)
            {
                // Heat already uses the exposed wall area. Carry it apart from
                // stress work and transport, which act on the pore opening.
                const GPU_OPERATOR_REAL wallHeat = directWallHeatFluxActive
                  ? wallThermalAreaFraction*directWallHeatFlux
                  : -wallThermalAreaFraction*kEffective*normalTemperatureGradient;
                *boundaryHeatPower = wallHeat*area;
                if (!finiteDevice(*boundaryHeatPower))
                {
                    ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
                    return false;
                }
            }
            else if (directWallHeatFluxActive != 0)
            {
                energyFlux +=
                    wallThermalAreaFraction*directWallHeatFlux;
            }
            else
            {
                energyFlux -=
                    wallThermalAreaFraction
                   *kEffective*normalTemperatureGradient;
            }
        }
    }

    if constexpr (faceSpeciesCount>1 && Mode!=ugkwp::FaceThermo::Single)
    {
        if (!ordinaryInviscid && ugkwp::speciesDiffusionActive(s,f,nei,boundaryKind,IncludeTurbulence))
        {
            constexpr int Ns=ugkwp::GasStateTraits<GasState>::speciesCount;
            GPU_OPERATOR_REAL Y[Ns], gradArea[Ns], diffusion[Ns], enthalpyFlux=GPU_OPERATOR_R(0.0);
            const GPU_OPERATOR_REAL w=clampRange(s.faceWeight[f],GPU_OPERATOR_R(0.0),GPU_OPERATOR_R(1.0));
            for(int k=0;k<Ns;++k)
            {
                const int o=k*s.nCells+own;
                const GPU_OPERATOR_REAL yo=s.gasSpecies.rho[o]/s.rho[own];
                if(paired)
                {
                    const int n=k*s.nCells+nei;
                    const GPU_OPERATOR_REAL yn=s.gasSpecies.rho[n]/s.rho[nei];
                    Y[k]=w*yo+(GPU_OPERATOR_R(1.0)-w)*yn;
                    const auto geometry=ugkptransport::makeInternalSnGradGeometry
                    (
                        ugkptransport::Vector3T<GPU_OPERATOR_GEOMETRY>{s.Cx[own],s.Cy[own],s.Cz[own]},
                        ugkptransport::Vector3T<GPU_OPERATOR_GEOMETRY>{mappedNeiCx,mappedNeiCy,mappedNeiCz},
                        ugkptransport::Vector3T<GPU_OPERATOR_GEOMETRY>{nx,ny,nz}
                    );

                    const GPU_OPERATOR_REAL lo=s.gasSpecies.limiter[own];
                    const GPU_OPERATOR_REAL ln=s.gasSpecies.limiter[nei];
                    gradArea[k]=area*ugkptransport::correctedSnGrad
                    (
                        yo,yn,ugkptransport::Vector3{lo*s.gasSpecies.gradX[o],lo*s.gasSpecies.gradY[o],lo*s.gasSpecies.gradZ[o]},
                        ugkptransport::Vector3{ln*s.gasSpecies.gradX[n],ln*s.gasSpecies.gradY[n],ln*s.gasSpecies.gradZ[n]},w,geometry
                    );
                }
                else
                {
                    Y[k]=s.gasSpecies.boundaryMassFraction[k*s.nFaces+f];
                    gradArea[k]=area*(Y[k]-yo)*s.deltaCoeffs[f];
                }
            }
            GPU_OPERATOR_REAL localD[Ns],diffusionRho,diffusionNut,diffusionT;
            ugkwp::gasFaceSpeciesTransportProperties(s,f,own,nei,left,right,IncludeTurbulence,
                localD,diffusionRho,diffusionNut,diffusionT);
            bool diffusionEvaluated=false;
            if(!ugkwp::correctedSpeciesDiffusion
            (
                Y,gradArea,diffusionRho,localD,diffusionNut,s.gasSpecies.turbulentSchmidt,
                diffusionT,s.gasSpecies.thermo,diffusion,enthalpyFlux,nativeRefinement,&diffusionEvaluated
            ))
            {ugkwp::gasRecordFaceFailure(s,f,!nativeRefinement&&!diffusionEvaluated?ugkwp::GasTransportCode::InvalidStorage:ugkwp::GasTransportCode::InvalidThermodynamics);return false;}
            for(int k=0;k<Ns;++k)speciesFlux[k]+=diffusion[k];
            energyFlux+=enthalpyFlux/area;
        }
    }
    const GPU_OPERATOR_REAL completeFlux[5]={massFlux*area,momentumFluxX*area,
        momentumFluxY*area,momentumFluxZ*area,energyFlux*area};
    for(int k=0;k<5;++k)if(!finiteDevice(completeFlux[k]))
    {
        using namespace ugkp::diagnostics;
        if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::NonFinite,10044,26,0,
            EntityKind::Face,f,k,completeFlux[k]));
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
        return false;
    }
    if constexpr(faceSpeciesCount>0)
        if(ugkwp::faceMixture<Mode>(s))
        {
            ugkwp::closeSpeciesTotal(speciesFlux,massCarrier,completeFlux[0]);
            for(int k=0;k<faceSpeciesCount;++k)s.gasSpecies.flux[k*s.nFaces+f]=speciesFlux[k];
        }
    massFluxArea = massFlux*area;
    momFluxXArea = momentumFluxX*area;
    momFluxYArea = momentumFluxY*area;
    momFluxZArea = momentumFluxZ*area;
    energyFluxArea = energyFlux*area;
    return numericalSuccess;
}

#pragma once
#include "GpuOperatorContract.cuh"
#include "gasTransport/MixtureThermo.H"
#include "Diagnostics.H"







template<bool Upwind=false,class GasState>
__device__ bool reconstructGasMixtureFace
(
    const GasState& s, const int c, const int f,
    GasPrimDevice& output, GPU_OPERATOR_REAL* massFractions, const bool nativeRefinement=false, bool* evaluated=nullptr,
    GPU_OPERATOR_REAL* reconstructedGasConstant=nullptr
)
{
    if(evaluated)*evaluated=false;
    constexpr int Ns=ugkwp::GasStateTraits<GasState>::speciesCount;
    if(!gasReconstructionStorageAvailable<Upwind>(s,c,f) || !massFractions || !s.gasSpecies.rho
        || (!Upwind && s.gasReconstruction==1 && (!s.gasSpecies.thermo.species
            || (Ns>1 && (!s.gasSpecies.limiter || !s.gasSpecies.gradX || !s.gasSpecies.gradY || !s.gasSpecies.gradZ)))))
    {
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return false;
    }
    using namespace ugkp::diagnostics;
    const GasPrimDevice centre=gasCellPrimitive(s,c);
    GPU_OPERATOR_REAL yc[Ns],dy[Ns];
    if(!ugkwp::mixtureMassFractionsFromDensities<GPU_OPERATOR_REAL,Ns>(
        s.gasSpecies.rho+c,centre.rho,s.gasSpecies.densityClosureTolerance,yc,s.diagnostics,s.nCells))
        return false;
    const int dependent=ugkwp::largestSpecies(yc);
    (void)nativeRefinement;
    if(Upwind||s.gasReconstruction!=1)
    {output=centre;for(int k=0;k<Ns;++k)massFractions[k]=yc[k];if(evaluated)*evaluated=true;return true;}
    if(!gasCoupledFaceStorageAvailable(s,f))
    {
        if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return false;
    }
    GPU_OPERATOR_GEOMETRY cx,cy,cz;
    periodicMappedCellCentre(s,f,c,cx,cy,cz);
    const GPU_OPERATOR_REAL dx=GPU_OPERATOR_R(s.faceCx[f]-cx), ddy=GPU_OPERATOR_R(s.faceCy[f]-cy), dz=GPU_OPERATOR_R(s.faceCz[f]-cz);
    ugkpcharacteristic::Increment increment
    {
        s.gasGradientLimiterRho[c]*(s.gradRhoX[c]*dx+s.gradRhoY[c]*ddy+s.gradRhoZ[c]*dz),
        s.gasGradientLimiterUx[c]*(s.gradUxX[c]*dx+s.gradUxY[c]*ddy+s.gradUxZ[c]*dz),
        s.gasGradientLimiterUy[c]*(s.gradUyX[c]*dx+s.gradUyY[c]*ddy+s.gradUyZ[c]*dz),
        s.gasGradientLimiterUz[c]*(s.gradUzX[c]*dx+s.gradUzY[c]*ddy+s.gradUzZ[c]*dz),
        s.gasGradientLimiterP[c]*(s.gradPx[c]*dx+s.gradPy[c]*ddy+s.gradPz[c]*dz)
    };
    const int nei=coupledFaceNeighbour(s,f);
    if(nei>=0)
    {
        if(nei>=s.nCells || !s.faceOwner || s.faceOwner[f]<0 || s.faceOwner[f]>=s.nCells
            || !s.gasSpecies.soundSpeed || !s.faceWeight || !s.Sfx || !s.Sfy || !s.Sfz || !s.magSf)
        {
            if(!ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
            return false;
        }
        const int other=c==s.faceOwner[f]?nei:s.faceOwner[f];
        const auto adjacent=gasCellPrimitive(s,other);
        const GPU_OPERATOR_REAL rl=sqrt(centre.rho),rr=sqrt(adjacent.rho);
        const GPU_OPERATOR_REAL sound=(rl*s.gasSpecies.soundSpeed[c]+rr*s.gasSpecies.soundSpeed[other])/(rl+rr);
        if(s.magSf[f]==GPU_OPERATOR_R(0.0))
        {
            recordFatal(s.diagnostics,makeRecord(Code::ZeroDenominator,30402,21,0,EntityKind::Face,f,-1,s.magSf[f],0,0,Quantity::Denominator));
            return false;
        }
        if(!::isfinite(s.faceWeight[f]))
        {
            recordFatal(s.diagnostics,makeRecord(Code::NonFinite,30403,21,0,EntityKind::Face,f,-1,s.faceWeight[f],0,0,Quantity::LinearSystem));
            return false;
        }
        const GPU_OPERATOR_REAL weight=clampRange(s.faceWeight[f],GPU_OPERATOR_R(0.0),GPU_OPERATOR_R(1.0));
        ugkpcharacteristic::Failure characteristicFailure;
        increment=ugkpcharacteristic::limitOneSide(increment,
            ugkpcharacteristic::Increment{adjacent.rho-centre.rho,adjacent.ux-centre.ux,
                adjacent.uy-centre.uy,adjacent.uz-centre.uz,adjacent.p-centre.p},
            s.Sfx[f]/s.magSf[f],s.Sfy[f]/s.magSf[f],s.Sfz[f]/s.magSf[f],
            rl*rr,sound,c==s.faceOwner[f]?GPU_OPERATOR_R(1.0)-weight:weight, &characteristicFailure);
        if(characteristicFailure.failed)
        {
            const auto code=characteristicFailure.zeroDenominator?Code::ZeroDenominator:
                (::isfinite(characteristicFailure.value)?Code::InvalidPhysicalState:Code::NonFinite);
            recordFatal(s.diagnostics,makeRecord(code,30400,21,0,EntityKind::Face,f,
                characteristicFailure.component,characteristicFailure.value,0,0,Quantity::LinearSystem));
            return false;
        }
    }
    if constexpr(Ns==1)dy[0]=0;
    else for(int k=0;k<Ns;++k)
    {
        const int i=k*s.nCells+c;
        dy[k]=s.gasSpecies.limiter[c]
            *(s.gasSpecies.gradX[i]*dx+s.gasSpecies.gradY[i]*ddy+s.gasSpecies.gradZ[i]*dz);
    }
    GasPrimDevice candidate{centre.rho+increment.rho,centre.ux+increment.ux,
        centre.uy+increment.uy,centre.uz+increment.uz,centre.p+increment.p,centre.T};


    GPU_OPERATOR_REAL y[Ns];
    const auto alpha=ugkwp::limitSpeciesSlope(yc,dependent,dy,y);
    for(int k=0;k<Ns;++k)
    {
        if(!ugkwp::gasFinite(y[k])||y[k]<GPU_OPERATOR_R(0)||y[k]>GPU_OPERATOR_R(1))
        {
            recordFatal(s.diagnostics,makeRecord(ugkwp::gasFinite(y[k])?Code::InvalidPhysicalState:Code::NonFinite,
                10048,21,0,EntityKind::Face,f,k,y[k],0,0,Quantity::MassFraction));
            return false;
        }
        if(alpha<GPU_OPERATOR_R(1)){
            const auto original=yc[k]+dy[k];
            if(original<GPU_OPERATOR_R(0)||original>GPU_OPERATOR_R(1))
                recordWarning(s.diagnostics,makeRecord(Code::FiniteYClip,10049,21,0,
                    EntityKind::Face,f,k,original,y[k],y[k],Quantity::MassFraction));
        }
    }
    const auto gasConstant=ugkwp::mixtureGasConstant(y,s.gasSpecies.thermo);
    const auto denominator=candidate.rho*gasConstant;
    if(denominator==GPU_OPERATOR_R(0.0))
    {
        recordFatal(s.diagnostics,makeRecord(Code::ZeroDenominator,10050,21,0,EntityKind::Face,f,-1,denominator,0,0,Quantity::Denominator));
        return false;
    }
    candidate.T=candidate.p/denominator;
    const GPU_OPERATOR_REAL primitives[]={candidate.T,candidate.rho,candidate.p,candidate.ux,candidate.uy,candidate.uz};
    for(int component=0;component<6;++component)
    {
        if(!ugkwp::gasFinite(primitives[component]))
        {
            const unsigned site=component==0?2105:(component==1?2106:(component==2?2107:2108));
            recordFatal(s.diagnostics,makeRecord(Code::NonFinite,site,21,0,EntityKind::Face,f,component,primitives[component],0,0,component==0?Quantity::Temperature:(component==1?Quantity::Density:(component==2?Quantity::Pressure:Quantity::Velocity))));
            return false;
        }
    }
    if(candidate.T<GPU_OPERATOR_R(0.0))
    {
        recordFatal(s.diagnostics,makeRecord(Code::NegativeTemperature,2104,21,0,EntityKind::Face,f,-1,candidate.T,0,0,Quantity::Temperature));
        return false;
    }
    output=candidate;for(int k=0;k<Ns;++k)massFractions[k]=y[k];

    if(reconstructedGasConstant)*reconstructedGasConstant=gasConstant;
    if(evaluated)*evaluated=true;
    return true;
}

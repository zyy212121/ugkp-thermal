
#pragma once
#include "gasWall/WallFamily.H"
#include "gasStencilDiagnostics.cuh"
#include "gasTransport/GasGeometryValidation.H"
#include "gasTransport/SpeciesBalance.H"

template<int Width,class GasState>
__device__ __forceinline__ void accumulateSpeciesGradients(
    GasState& s,int c,int start,int count,int first,int dependent,GPU_OPERATOR_REAL invV,
    ugkwp::PureSpeciesStencil& support,GPU_OPERATOR_REAL& sumX,GPU_OPERATOR_REAL& sumY,GPU_OPERATOR_REAL& sumZ)
{
    using R=GPU_OPERATOR_REAL;
    int offset[Width];
    R centre[Width],gx[Width]{},gy[Width]{},gz[Width]{};
    #pragma unroll
    for(int i=0;i<Width;++i){
        const int row=first+i;
        offset[i]=(row<dependent?row:row+1)*s.nCells;
        const R partial=s.gasSpecies.rho[offset[i]+c];
        support.observeOther(partial);
        centre[i]=partial/s.rho[c];
    }
    for(int i=0;i<count;++i){
        const int f=s.cellFaceId[start+i],own=s.faceOwner[f],nei=coupledFaceNeighbour(s,f);
        const R sign=own==c?R(1):R(-1);
        const R sx=sign*s.Sfx[f],sy=sign*s.Sfy[f],sz=sign*s.Sfz[f];
        const R w=nei>=0?clampRange(s.faceWeight[f],R(0),R(1)):R(0);
        const bool fixed=nei<0 && s.riemannBoundaryKind[f]==0 && s.gasSpecies.compositionBoundaryFixed[f]!=0;
        #pragma unroll
        for(int j=0;j<Width;++j){
            R value=centre[j];
            if(nei>=0){
                const R a=s.gasSpecies.rho[offset[j]+own],b=s.gasSpecies.rho[offset[j]+nei];
                support.observeOther(own==c?b:a);
                value=w*a/s.rho[own]+(R(1)-w)*b/s.rho[nei];
            }else if(fixed){
                const int row=first+j;
                const int k=row<dependent?row:row+1;
                value=s.gasSpecies.boundaryMassFraction[k*s.nFaces+f];
                support.observeOther(value);
            }
            gx[j]+=sx*value;gy[j]+=sy*value;gz[j]+=sz*value;
        }
    }
    #pragma unroll
    for(int j=0;j<Width;++j){
        const int slot=offset[j]+c;
        s.gasSpecies.gradX[slot]=gx[j]*invV;
        s.gasSpecies.gradY[slot]=gy[j]*invV;
        s.gasSpecies.gradZ[slot]=gz[j]*invV;
        sumX+=s.gasSpecies.gradX[slot];
        sumY+=s.gasSpecies.gradY[slot];
        sumZ+=s.gasSpecies.gradZ[slot];
    }
}

template<class GasState>
__global__ void computeGasPrimitiveGradientsKernel
(
    GasState* sp,
    const bool nativeRefinement=false,
    int* pureSpecies=nullptr
)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }
    if(pureSpecies)pureSpecies[c]=-1;

    GPU_OPERATOR_REAL grx = GPU_OPERATOR_R(0.0), gry = GPU_OPERATOR_R(0.0), grz = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL guxx = GPU_OPERATOR_R(0.0), guxy = GPU_OPERATOR_R(0.0), guxz = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL guyx = GPU_OPERATOR_R(0.0), guyy = GPU_OPERATOR_R(0.0), guyz = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL guzx = GPU_OPERATOR_R(0.0), guzy = GPU_OPERATOR_R(0.0), guzz = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL gpx = GPU_OPERATOR_R(0.0), gpy = GPU_OPERATOR_R(0.0), gpz = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL gtx = GPU_OPERATOR_R(0.0), gty = GPU_OPERATOR_R(0.0), gtz = GPU_OPERATOR_R(0.0);
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    if(!gasStencilRangeValid(s,c,start,count))return;
    GasPrimDevice centre{};
    GPU_OPERATOR_REAL tMin=s.Tgas[c],tMax=tMin;
    const bool limitEnergy=s.gasReconstruction==2 && !ugkwp::mixtureGasActive(s);
    if(count) {
        if(!gasProducerScalarValid(s,c,s.Tgas[c],30041,true))return;
        centre=gradientCellPrimitive(s,c);
    }
    for (int i = 0; i < count; ++i)
    {
        const int f = s.cellFaceId[start + i];
        if(!gasStencilFaceValid(s,c,f))return;

        const GPU_OPERATOR_REAL sign = s.faceOwner[f] == c ? GPU_OPERATOR_R(1.0) : -GPU_OPERATOR_R(1.0);
        const GPU_OPERATOR_REAL sx = sign*s.Sfx[f];
        const GPU_OPERATOR_REAL sy = sign*s.Sfy[f];
        const GPU_OPERATOR_REAL sz = sign*s.Sfz[f];
        const GasPrimDevice qf =
            riemannFacePrimitiveForGradient<GasState,true>(s,c,f,nativeRefinement,&centre);
        if(!gasProducerScalarValid(s,c,qf.rho,30125)
            ||!gasProducerScalarValid(s,c,qf.ux,30126)
            ||!gasProducerScalarValid(s,c,qf.uy,30127)
            ||!gasProducerScalarValid(s,c,qf.uz,30128)
            ||!gasProducerScalarValid(s,c,qf.p,30129)
            ||!gasProducerScalarValid(s,c,qf.T,30130,true))return;
        if (limitEnergy)
        {
            const auto t=(f<s.nInternalFaces || isPeriodicFace(s,f))
                ? s.Tgas[oppositeCellAcrossFace(c,s.faceOwner[f],s.faceNeighbour[f])] : qf.T;
            tMin=fmin(tMin,t);
            tMax=fmax(tMax,t);
        }
        grx += qf.rho*sx; gry += qf.rho*sy; grz += qf.rho*sz;
        guxx += qf.ux*sx; guxy += qf.ux*sy; guxz += qf.ux*sz;
        guyx += qf.uy*sx; guyy += qf.uy*sy; guyz += qf.uy*sz;
        guzx += qf.uz*sx; guzy += qf.uz*sy; guzz += qf.uz*sz;
        gpx += qf.p*sx; gpy += qf.p*sy; gpz += qf.p*sz;
        gtx += qf.T*sx; gty += qf.T*sy; gtz += qf.T*sz;
    }

    const GPU_OPERATOR_REAL invV = GPU_OPERATOR_R(1.0)/clampMin(s.V[c], OfSmall);
    s.gradRhoX[c] = grx*invV; s.gradRhoY[c] = gry*invV; s.gradRhoZ[c] = grz*invV;
    s.gradUxX[c] = guxx*invV; s.gradUxY[c] = guxy*invV; s.gradUxZ[c] = guxz*invV;
    s.gradUyX[c] = guyx*invV; s.gradUyY[c] = guyy*invV; s.gradUyZ[c] = guyz*invV;
    s.gradUzX[c] = guzx*invV; s.gradUzY[c] = guzy*invV; s.gradUzZ[c] = guzz*invV;
    s.gradPx[c] = gpx*invV; s.gradPy[c] = gpy*invV; s.gradPz[c] = gpz*invV;
    s.gradTX[c] = gtx*invV; s.gradTY[c] = gty*invV; s.gradTZ[c] = gtz*invV;
    if (limitEnergy)
        s.gasGradientLimiterT[c]=(tMin<s.Tgas[c] && s.Tgas[c]<tMax)
            ? GPU_OPERATOR_R(1.0) : GPU_OPERATOR_R(0.0);
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 1)
    {
        if (ugkwp::mixtureGasActive(s))
        {
            constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
            int dependent=0;
            for(int k=1;k<N;++k)
                if(s.gasSpecies.rho[k*s.nCells+c]>s.gasSpecies.rho[dependent*s.nCells+c])dependent=k;
            ugkwp::PureSpeciesStencil support{
                pureSpecies&&s.gasSpecies.rho[dependent*s.nCells+c]==s.rho[c]?dependent:-1};
            GPU_OPERATOR_REAL sumX=0,sumY=0,sumZ=0;
            constexpr int width=4,rows=N-1,tail=rows%width;
            for(int first=0;first<rows-tail;first+=width)
                accumulateSpeciesGradients<width>(s,c,start,count,first,dependent,invV,support,sumX,sumY,sumZ);
            if constexpr(tail>0)
                accumulateSpeciesGradients<tail>(s,c,start,count,rows-tail,dependent,invV,support,sumX,sumY,sumZ);
            s.gasSpecies.gradX[dependent*s.nCells+c]=-sumX;
            s.gasSpecies.gradY[dependent*s.nCells+c]=-sumY;
            s.gasSpecies.gradZ[dependent*s.nCells+c]=-sumZ;
            if(pureSpecies)pureSpecies[c]=support.carrier;
        }
    }
}

// Compute one face contribution. Split wall polygons must not change the
// constraint when their areas add back to the original wall area.
template<bool Production,class GasState>
__device__ GPU_OPERATOR_REAL sstWallFaceTarget(const GasState& s,int f,int owner,GPU_OPERATOR_REAL production)
{
    const int slot=ugkwp::gasBoundaryLayerFaceSlot(s,f);
    if constexpr(ugkwp::GasBoundaryLayerCapability<GasState>::value)
    {
        if(slot>=0 && ugkwp::gasBoundaryLayerSlotReady(s,slot))
        {
            const auto& closure=s.gasBoundaryLayer.sst[slot];
            if constexpr(Production)
            {
                if(closure.kFluxCount>0)return production;
                return closure.wallShearStress/s.rho[owner]
                    *sqrt(sqrt(s.sstWallCmu))*sqrt(s.k[owner])/(s.sstWallKappa*closure.ownerDistance);
            }
            else if(!ugkwp::gasBoundaryLayerUsesMacroSst(s))return closure.ownerOmega;
        }
    }
    const bool lowRe=!ugkwp::gaswall::algebraicFace(s,f)
        && !(slot>=0 && ugkwp::gasBoundaryLayerUsesMacroSst(s));
    if constexpr(Production)if(lowRe)return production;
    const GPU_OPERATOR_REAL rhoSafe=clampMin(riemannFacePrimitiveForGradient(s,owner,f).rho,s.rhoMin);
    const GPU_OPERATOR_REAL nu=ugkwp::gasFaceMolecularViscosity(s,f,owner,-1)/rhoSafe;
    if(lowRe)return ugkwp::sstLowReWallOmega(nu,GPU_OPERATOR_R(s.sstWallDistance[owner]),s.sstCoefficients);
    const GPU_OPERATOR_REAL wallUx = s.riemannBoundaryUFix[f] != 0
      ? s.riemannBoundaryUx[f] : GPU_OPERATOR_R(0.0);
    const GPU_OPERATOR_REAL wallUy = s.riemannBoundaryUFix[f] != 0
      ? s.riemannBoundaryUy[f] : GPU_OPERATOR_R(0.0);
    const GPU_OPERATOR_REAL wallUz = s.riemannBoundaryUFix[f] != 0
      ? s.riemannBoundaryUz[f] : GPU_OPERATOR_R(0.0);
    const GPU_OPERATOR_REAL dux = s.Ux[owner] - wallUx;
    const GPU_OPERATOR_REAL duy = s.Uy[owner] - wallUy;
    const GPU_OPERATOR_REAL duz = s.Uz[owner] - wallUz;
    const GPU_OPERATOR_REAL y = clampMin(GPU_OPERATOR_R(s.sstWallDistance[owner]), OfVSmall);
    const GPU_OPERATOR_REAL magGradU = sqrt(dux*dux + duy*duy + duz*duz)*s.deltaCoeffs[f];
    const auto target=ugkpwall::omegaWallFunctionState
    (
        s.k[owner],
        magGradU,
        y,
        nu,
        s.sstCoefficients.beta1,
        s.sstWallCmu,
        s.sstWallKappa,
        s.sstWallE, production, s.diagnostics, f,
        s.gasScalarSolvers.laminarMaximumIterations, s.gasScalarSolvers.laminarRelativeTolerance
    );
    return Production ? target.production : target.omega;
}

template<bool Production,class GasState>
__device__ GPU_OPERATOR_REAL sstWallTarget(const GasState& s,int c,GPU_OPERATOR_REAL value)
{
    const int one=s.sstWallOwnerFace[c];
    if(one==-1)return value;
    if(one>=0)return sstWallFaceTarget<Production>(s,one,c,value);
    const int start=s.cellPlaneStart[c],count=s.cellPlaneCount[c];
    if(!gasStencilRangeValid(s,c,start,count))return GPU_OPERATOR_REAL(NAN);
    GPU_OPERATOR_REAL sum=0,area=0;
    for(int i=start;i<start+count;++i)
    {
        const int f=s.cellFaceId[i];
        if(!gasStencilFaceIndexValid(s,c,f))return GPU_OPERATOR_REAL(NAN);
        if(f<s.nInternalFaces || s.riemannBoundaryKind[f]!=2)continue;
        const GPU_OPERATOR_REAL a=s.magSf[f];
        sum+=a*sstWallFaceTarget<Production>(s,f,c,value);
        area+=a;
    }
    return area>0 ? sum/area : GPU_OPERATOR_REAL(NAN);
}

template<class GasState>
__device__ GPU_OPERATOR_REAL sstBoundaryValue
(
    const GasState& s,
    const int f,
    const int owner,
    const bool omegaField
)
{
    const GPU_OPERATOR_REAL centre = omegaField ? s.omega[owner] : s.k[owner];
    const int boundaryKind = s.riemannBoundaryKind[f];
    if (boundaryKind == 2)
    {
        if (!omegaField)
        {


            return !ugkwp::gaswall::algebraicFace(s,f) && ugkwp::gasBoundaryLayerFaceSlot(s,f)<0
              ? GPU_OPERATOR_R(0.0) : centre;
        }

        return centre;
    }
    if (boundaryKind == 1 || boundaryKind == 3 || boundaryKind == 4)
    {
        return centre;
    }

    const int mode = omegaField
      ? s.sstBoundaryOmegaMode[f] : s.sstBoundaryKMode[f];
    const GPU_OPERATOR_REAL prescribed = omegaField
      ? s.sstBoundaryOmega[f] : s.sstBoundaryK[f];
    if (mode == 1)
    {
        return prescribed;
    }
    if (mode == 2)
    {


        return s.gasPhiRho[f] >= GPU_OPERATOR_R(0.0) ? centre : prescribed;
    }
    return centre;
}

template<class GasState>
__device__ GPU_OPERATOR_REAL sstFaceDensity(const GasState& s, const int f)
{
    const int own = s.faceOwner[f];
    const int nei = coupledFaceNeighbour(s, f);
    if (nei >= 0)
    {
        const GPU_OPERATOR_REAL weight = clampRange
        (
            s.faceWeight[f], GPU_OPERATOR_R(0.0), GPU_OPERATOR_R(1.0)
        );
        return clampMin
        (
            weight*s.rho[own] + (GPU_OPERATOR_R(1.0) - weight)*s.rho[nei],
            s.rhoMin
        );
    }
    return clampMin(riemannFacePrimitiveForGradient(s, own, f).rho, s.rhoMin);
}

template<class GasState>
__device__ void applySstWallFunctionStateCell(GasState& s, const int c, const bool nativeRefinement=false)
{

    if(ugkp::diagnostics::hasFatal(s.diagnostics))return;
    if
    (
        c >= s.nCells
     || s.sstConfigured == 0
    )
    {
        return;
    }

    if(s.sstWallOwnerFace[c]==-1)return;
    const int slot=ugkwp::gasBoundaryLayerOwnerSlot(s,c);
    if(slot>=0 && !ugkwp::gasBoundaryLayerSlotReady(s,slot))
    {
        if(!ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");
        return;
    }
    const auto target=sstWallTarget<false>(s,c,s.omega[c]);
    if(!gasProducerScalarValid(s,c,target,30050))return;
    if(nativeRefinement && !(target>GPU_OPERATOR_R(0))){
        if(!ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::NonFiniteState))asm("trap;");
        return;
    }
    const auto wallOmega=clampMin(target,s.sstOmegaMin);
    const auto wallRhoOmega=clampMin(s.rho[c],s.rhoMin)*wallOmega;
    if(!gasProducerScalarValid(s,c,wallRhoOmega,30131))return;
    s.omega[c]=wallOmega;
    s.rhoOmega[c]=wallRhoOmega;
}

template<class GasState>
__global__ void applySstWallFunctionStateKernel(GasState* sp, const bool nativeRefinement=false)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    applySstWallFunctionStateCell
    (
        *sp, blockIdx.x*blockDim.x + threadIdx.x, nativeRefinement
    );
}

template<class GasState>
__global__ void initialiseSstConservativeStateKernel(GasState* sp, bool initializeInventory=true)
{
    GasState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c == 0 && s.sstConfigured != 0)
    {
        const GPU_OPERATOR_REAL PrRatio =
            s.gasPrClamped/clampMin(s.turbulentPrandtl, OfSmall);
        s.sstJayatillekeP = ugkpwall::jayatillekeSmoothP(PrRatio);
        s.sstThermalYPlus = ugkpwall::jayatillekeThermalYPlus
        (
            PrRatio,
            s.sstWallKappa,
            s.sstWallE, s.diagnostics, c,
            s.gasScalarSolvers.thermalMaximumIterations, s.gasScalarSolvers.thermalRelativeTolerance
        );
    }
    if (!initializeInventory || c >= s.nCells || s.sstConfigured == 0)
    {
        return;
    }
    const GPU_OPERATOR_REAL rhoSafe = clampMin(s.rho[c], s.rhoMin);
    if(!gasProducerScalarValid(s,c,s.rho[c],30051)||!gasProducerScalarValid(s,c,s.k[c],30114)
        ||!gasProducerScalarValid(s,c,s.omega[c],30115))return;
    const GPU_OPERATOR_REAL kSafe = clampMin(s.k[c], s.sstKMin);
    const GPU_OPERATOR_REAL omegaSafe =
        clampMin(s.omega[c], s.sstOmegaMin);
    if(!gasProducerScalarValid(s,c,rhoSafe*kSafe,30052)||!gasProducerScalarValid(s,c,rhoSafe*omegaSafe,30116))return;
    s.k[c] = kSafe;
    s.omega[c] = omegaSafe;
    s.rhoK[c] = rhoSafe*kSafe;
    s.rhoOmega[c] = rhoSafe*omegaSafe;
    s.rhoKInitial[c] = s.rhoK[c];
    s.rhoOmegaInitial[c] = s.rhoOmega[c];
    s.nut[c] = GPU_OPERATOR_R(0.0);
}

template<class GasState>
__device__ void recoverSstPrimitiveCell(GasState& s, const int c, const bool nativeRefinement=false)
{

    if(ugkp::diagnostics::hasFatal(s.diagnostics))return;
    if (c >= s.nCells || s.sstConfigured == 0)
    {
        return;
    }
    const GPU_OPERATOR_REAL rhoSafe = clampMin(s.rho[c], s.rhoMin);
    if(!gasProducerScalarValid(s,c,s.rho[c],30053)||!gasProducerScalarValid(s,c,s.rhoK[c],30117)
        ||!gasProducerScalarValid(s,c,s.rhoOmega[c],30118))return;
    const GPU_OPERATOR_REAL rhoKFloor = rhoSafe*s.sstKMin;
    const GPU_OPERATOR_REAL rhoOmegaFloor = rhoSafe*s.sstOmegaMin;
    gasInventoryFloorWarning(s,c,s.rhoK[c],rhoKFloor,0,2624,26);
    gasInventoryFloorWarning(s,c,s.rhoOmega[c],rhoOmegaFloor,1,2624,26);
    s.rhoK[c] = clampMin(s.rhoK[c], rhoKFloor);
    s.rhoOmega[c] =
        clampMin(s.rhoOmega[c], rhoOmegaFloor);
    s.k[c] = s.rhoK[c]/rhoSafe;
    s.omega[c] = s.rhoOmega[c]/rhoSafe;
    if (ugkwp::gasBoundaryLayerOwnerSlot(s,c)<0
        || ugkwp::gasBoundaryLayerSlotReady(s,ugkwp::gasBoundaryLayerOwnerSlot(s,c)))
    {




        applySstWallFunctionStateCell(s, c,nativeRefinement);
    }
}

template<class GasState>
__global__ void recoverSstPrimitivesKernel(GasState* sp, const bool nativeRefinement=false)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    recoverSstPrimitiveCell(*sp, blockIdx.x*blockDim.x + threadIdx.x,nativeRefinement);
}

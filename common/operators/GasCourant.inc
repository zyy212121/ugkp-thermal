// Shared acoustic and optional explicit diffusion stability operator.
// Included inside the gas backend namespace, like SstSourceAdvance.inc.
template<class GasState>
__device__ inline GPU_OPERATOR_REAL gasDiffusiveConductance
(
    const GasState& s, int f, int owner, int neighbour
)
{
    using R=GPU_OPERATOR_REAL;
    const int kind=neighbour>=0 ? 0 : s.riemannBoundaryKind[f];
    if (kind==1 || kind==3 || kind==4) return R(0);
    const int right=neighbour>=0 ? neighbour : owner;
    const R w=neighbour>=0 ? clampRange(s.faceWeight[f],R(0),R(1)) : R(1);
    R cpL=s.gasCp, cpR=s.gasCp, cvL=cpL-s.Rgas, cvR=cvL;
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount>0) {
        if (ugkwp::mixtureGasActive(s)) {
            cpL=s.gasSpecies.heatCapacity[owner];
            cpR=s.gasSpecies.heatCapacity[right];
            cvL=cpL-s.gasSpecies.gasConstant[owner];
            cvR=cpR-s.gasSpecies.gasConstant[right];
        }
    }
    const R mu=ugkwp::gasFaceMolecularViscosity(s,f,owner,neighbour);
    const R lambda=gasFaceMolecularConductivity(s,f,owner,neighbour,mu);
    R sigma=0;
    ugkwp::transport::EddyTransport<R> eddy{};
    if (s.sstConfigured && kind!=2) {
        eddy=ugkwp::transport::interpolateEddy<R>(w,s.rho[owner]*s.nut[owner],
            s.rho[right]*s.nut[right],cpL,cpR,s.turbulentPrandtl);
        // No lagged F1: bound both blended coefficients by their endpoints.
        const auto& p=s.sstCoefficients;
        sigma=fmax(fmax(p.alphaK1,p.alphaK2),fmax(p.alphaOmega1,p.alphaOmega2));
    }
    const R diagonal=ugkwp::transport::conductance<R>(mu,lambda,eddy,fmin(cvL,cvR),
        sigma,s.magSf[f],s.deltaCoeffs[f]);
    if (!(cvL>0 && cvR>0 && mu>=0 && lambda>=0 && eddy.viscosity>=0 &&
        eddy.conductivity>=0 && diagonal>=0) || !ugkwp::gasFinite(diagonal)) {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);
        return ugkwp::gasThermoDetail::invalidValue<R>();
    }
    return diagonal;
}

template<class GasState, bool WithDiffusion=false>
__global__ void computeGasCourantFieldKernel(GasState* sp,const GPU_OPERATOR_TIME dt,const bool nativeRefinement=false,
    GPU_OPERATOR_REAL* internalEdge=nullptr,const int* pureSpecies=nullptr)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const int f = blockIdx.x*blockDim.x + threadIdx.x;
    if (f >= s.nFaces)
    {
        return;
    }

    // Both fields are scratch until the Riemann pass overwrites them. No
    // face allocation or second walk of the cell stencils is necessary.
    if constexpr (WithDiffusion) s.gasPhiRhoUx[f]=GPU_OPERATOR_R(0);
    ugkwp::GasFaceFrame<GPU_OPERATOR_REAL> meshFrame;
    if(ugkwp::gasMovingGeometry(s))
    {
        bool evaluated=false;
        if(!ugkwp::gasGeometryFaceFrame(s,f,dt,meshFrame,&evaluated))
        {
            const bool recorded=ugkwp::gasRecordFaceFailure(s,f,evaluated?ugkwp::GasTransportCode::InvalidGeometry:ugkwp::GasTransportCode::InvalidStorage);
            if(nativeRefinement || !evaluated)
            {
                s.gasPhiRhoE[f]=ugkwp::gasThermoDetail::invalidValue<GPU_OPERATOR_REAL>();
                if(!recorded)asm("trap;");return;
            }
        }
    }

    const int own = s.faceOwner[f];
    if (own < 0 || own >= s.nCells)
    {
        gasStencilIndexFailure(s,own,own,30020);
        s.gasPhiRhoE[f] = GPU_OPERATOR_R(0.0);
        return;
    }
    if
    (
        f >= s.nInternalFaces
     &&
        (
            (s.riemannBoundaryKind[f] == 1 && !ugkwp::gasSlipSweepResolved(s,f,own))
         || s.riemannBoundaryKind[f] == 3
         || s.riemannBoundaryKind[f] == 4
        )
    )
    {
        s.gasPhiRhoE[f] = GPU_OPERATOR_R(0.0);
        return;
    }

    const GPU_OPERATOR_REAL area = clampMin(s.magSf[f], OfSmall);
    const GPU_OPERATOR_REAL nx = s.Sfx[f]/area;
    const GPU_OPERATOR_REAL ny = s.Sfy[f]/area;
    const GPU_OPERATOR_REAL nz = s.Sfz[f]/area;
    const GasPrimDevice left = gasCellPrimitive(s,own);
    GasPrimDevice right = left;
    if (f < s.nInternalFaces || isPeriodicFace(s, f))
    {
        const int nei = s.faceNeighbour[f];
        if (nei < 0 || nei >= s.nCells)
        {
            gasStencilIndexFailure(s,own,nei,30021);
            s.gasPhiRhoE[f] = GPU_OPERATOR_R(0.0);
            return;
        }
        right = gasCellPrimitive(s,nei);
    }
    else if
    (
        s.riemannBoundaryKind[f] != 1
     && s.riemannBoundaryKind[f] != 2
    )
    {
        right = riemannBoundaryState(s, f, left,nullptr,nativeRefinement);
    }
    GPU_OPERATOR_REAL unLeft = left.ux*nx + left.uy*ny + left.uz*nz;
    GPU_OPERATOR_REAL unRight = right.ux*nx + right.uy*ny + right.uz*nz;
    if constexpr (ugkwp::GasGeometryCapability<GasState>::value)
        if(ugkwp::gasMovingGeometry(s))
        {
            const GPU_OPERATOR_REAL meshNormal=meshFrame.meshVolumeRate/meshFrame.area;
            unLeft-=meshNormal;unRight-=meshNormal;
        }
    GPU_OPERATOR_REAL aLeft = sqrt(clampMin(s.gammaGas*left.p/left.rho, OfSmall));
    GPU_OPERATOR_REAL aRight = sqrt(clampMin(s.gammaGas*right.p/right.rho, OfSmall));
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount > 0)
        if(ugkwp::mixtureGasActive(s))
        {
            aLeft=s.gasSpecies.soundSpeed[own];
            const int other=coupledFaceNeighbour(s,f);
            aRight=s.gasSpecies.soundSpeed[other>=0?other:own];
            if(other<0 && s.riemannBoundaryKind[f]!=1 && s.riemannBoundaryKind[f]!=2)
            {
                constexpr int Ns=ugkwp::GasStateTraits<GasState>::speciesCount;
                GPU_OPERATOR_REAL y[Ns];
                for(int k=0;k<Ns;++k)y[k]=s.gasSpecies.compositionBoundaryFixed[f]
                    ?s.gasSpecies.boundaryMassFraction[k*s.nFaces+f]:s.gasSpecies.rho[k*s.nCells+own]/s.rho[own];
                const GPU_OPERATOR_REAL R=ugkwp::mixtureGasConstant(y,s.gasSpecies.thermo);
                const GPU_OPERATOR_REAL cv=ugkwp::mixtureHeatCapacity(y,right.T,s.gasSpecies.thermo);
                aRight=sqrt((cv+R)/cv*R*right.T);
            }
        }
    if(!gasProducerScalarValid(s,own,unLeft,30022)||!gasProducerScalarValid(s,own,unRight,30101)
        ||!gasProducerScalarValid(s,own,aLeft,30102)||!gasProducerScalarValid(s,own,aRight,30103))
    {s.gasPhiRhoE[f]=GPU_OPERATOR_R(0.0);return;}
    const GPU_OPERATOR_REAL spectralRadius = fmax
    (
        fabs(unLeft) + aLeft,
        fabs(unRight) + aRight
    );
    const GPU_OPERATOR_REAL amaxSf = spectralRadius*area;
    if constexpr (WithDiffusion) {
        using R=GPU_OPERATOR_REAL;
        const int other=coupledFaceNeighbour(s,f);
        const R g=gasDiffusiveConductance(s,f,own,other);
        R species=0;
        constexpr int N=ugkwp::GasStateTraits<GasState>::speciesCount;
        if constexpr(N>1){
            // Both complete gradient stencils must occupy the very same
            // simplex vertex. Then even the nonorthogonal correction is
            // identically zero. Leave the actual physical flux unchanged.
            const bool zero=f<s.nInternalFaces&&ugkwp::PureSpeciesStencil::matches(pureSpecies,own,other);
            if(!zero&&ugkwp::speciesDiffusionActive(s,f,other,other>=0?0:s.riemannBoundaryKind[f],true)){
                R D[N],rho,nut,T;
                ugkwp::gasFaceSpeciesTransportProperties(s,f,own,other,left,right,true,D,rho,nut,T);
                species=ugkwp::transport::speciesMobilityBound(D,rho,nut,
                    R(s.gasSpecies.turbulentSchmidt))*R(s.magSf[f])*R(s.deltaCoeffs[f]);
                if(!ugkwp::gasFinite(species)||species<0){
                    ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);
                    s.gasPhiRhoE[f]=ugkwp::gasThermoDetail::invalidValue<R>();
                    return;
                }
            }
        }
        if(internalEdge && f<s.nInternalFaces){
            internalEdge[f]=g;
            if constexpr(N>1)s.gasPhiRhoUx[f]=species;
        }else s.gasPhiRhoUx[f]=g<species?species:g;
    }

    s.gasPhiRhoE[f] = nativeRefinement && !ugkwp::gasFinite(amaxSf) ? OfGreat : amaxSf;
    if(!ugkwp::gasFinite(amaxSf))ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::NonFiniteState);
}

template<class GasState, bool WithDiffusion=false>
__global__ void computeGasConvectiveCourantByCellKernel
(
    GasState* sp,
    const GPU_OPERATOR_TIME dt,
    const bool nativeRefinement=false,
    const GPU_OPERATOR_REAL diffusionWeight=GPU_OPERATOR_R(0),
    const GPU_OPERATOR_REAL* internalEdge=nullptr,
    ugkwp::transport::DefectRate<GPU_OPERATOR_REAL>* terms=nullptr,
    const GPU_OPERATOR_REAL localCourant=GPU_OPERATOR_R(0),
    const GPU_OPERATOR_TIME localCap=0
)
{
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    GasState& s = *sp;
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    if (c >= s.nCells)
    {
        return;
    }

    GPU_OPERATOR_REAL stabilityVolume=s.V[c];
    if(ugkwp::gasMovingGeometry(s))
    {
        GPU_OPERATOR_REAL oldVolume,newVolume;
        bool evaluated=false;
        if(!ugkwp::gasGeometryCellVolumes(s,c,dt,oldVolume,newVolume,&evaluated))
        {
            const bool recorded=ugkwp::gasRecordCellFailure(s,c,evaluated?ugkwp::GasTransportCode::InvalidGeometry:ugkwp::GasTransportCode::InvalidStorage);
            if(nativeRefinement || !evaluated)
            {s.gasFluxPositivityScale[c]=ugkwp::gasThermoDetail::invalidValue<GPU_OPERATOR_REAL>();if(!recorded)asm("trap;");return;}
        }
        stabilityVolume=fmin(oldVolume,newVolume);
    }
    GPU_OPERATOR_REAL sumAmaxSf = GPU_OPERATOR_R(0.0);
    GPU_OPERATOR_REAL diffusionSum=0, internal=0, species=0;
    const int start = s.cellPlaneStart[c];
    const int count = s.cellPlaneCount[c];
    if(!gasStencilRangeValid(s,c,start,count))return;
    if (count>0 && (start<0 || !s.cellFaceId)){if(!ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidStorage))asm("trap;");return;}
    for (int i = 0; i < count; ++i)
    {
        const int f = s.cellFaceId[start + i];
        if(!gasStencilFaceIndexValid(s,c,f))return;
        if(ugkwp::gasFaceFailure(s,f)==int(ugkwp::GasTransportCode::InvalidStorage))
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidStorage);
        const auto aperture=ugkwp::gasFaceAperture(s,f);
        sumAmaxSf += aperture*s.gasPhiRhoE[f];
        if constexpr (WithDiffusion) {
            if(internalEdge && f<s.nInternalFaces){
                internal+=aperture*internalEdge[f];
                if constexpr(ugkwp::GasStateTraits<GasState>::speciesCount>1)
                    species+=aperture*s.gasPhiRhoUx[f];
            }else diffusionSum+=aperture*s.gasPhiRhoUx[f];
        }
    }

    const GPU_OPERATOR_REAL aperture=ugkwp::gasCellAperture(s,c);
    if (!(aperture>GPU_OPERATOR_R(0) && aperture<=GPU_OPERATOR_R(1)))
    {
        gasCellPhysicalDiagnostic(s,c,30,ugkp::diagnostics::Code::InvalidPhysicalState,aperture);
        return;
    }
    const auto step=GPU_OPERATOR_R(ugkwp::gasResidentStepDt(s,dt));
    GPU_OPERATOR_REAL co=GPU_OPERATOR_R(0.5)*step*sumAmaxSf/(aperture*clampMin(stabilityVolume, OfSmall));
    if constexpr (WithDiffusion) {
        const auto mass=GPU_OPERATOR_R(s.rho[c]*aperture*stabilityVolume);
        if(terms) {
            using R=GPU_OPERATOR_REAL;
            // Transmissibility excludes the aperture. Each cell takes its
            // own open volume exactly once, including for a moving mesh.
            terms[c]={internal,diffusionSum+R(.5)*sumAmaxSf*R(s.rho[c])};
            co=ugkwp::transport::DefectScheme<R>::courant(co,diffusionWeight,
                step*diffusionSum/mass,step*internal/mass,step*species/mass);
        } else co=ugkwp::transport::combinedCourant(co,diffusionWeight,step,diffusionSum,mass);
        if (!(mass>0) || !ugkwp::gasFinite(mass) || co<0) {
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidThermodynamics);
            co=ugkwp::gasThermoDetail::invalidValue<GPU_OPERATOR_REAL>();
        }
    }
    if constexpr(WithDiffusion&&ugkwp::HasGasPseudoTime<GasState>::value){
        if(localCourant>0){
            // A unit interval is supplied to the Courant pass for LTS.
            // Reuse this gather instead of reading every face twice from
            // consecutive neighbourhoods in an application-local kernel.
            const auto rate=co+(s.sstConfigured?s.omega[c]:GPU_OPERATOR_R(0));
            if(!ugkwp::gasFinite(rate)||rate<0||!s.gasPseudoDt){
                ugkwp::gasRecordCellFailure(s,c,!s.gasPseudoDt?ugkwp::GasTransportCode::InvalidStorage
                    :ugkwp::GasTransportCode::InvalidThermodynamics);
                return;
            }
            s.gasPseudoDt[c]=fmin(localCap,GPU_OPERATOR_TIME(localCourant/
                fmax(rate,std::numeric_limits<GPU_OPERATOR_REAL>::min())));
        }
    }
    s.gasFluxPositivityScale[c] = nativeRefinement && !ugkwp::gasFinite(co) ? OfGreat : co;
    if(!ugkwp::gasFinite(co))ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::NonFiniteState);
}

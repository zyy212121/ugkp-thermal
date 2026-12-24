#pragma once
// Included in chmt::transport after the shared gas operators.  The acoustic
// Courant kernel has already validated the stencils and filled its cell field.
// Reuse the face scratch array only until the next flux evaluation.
template<class State>
__global__ void chmtDiffusionConductance(State* sp) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    using R=GPU_OPERATOR_REAL;
    const int f=blockIdx.x*blockDim.x+threadIdx.x;
    if(f>=s.nFaces)return;
    const int o=s.faceOwner[f];
    const int n=(f<s.nInternalFaces || isPeriodicFace(s,f))?s.faceNeighbour[f]:-1;
    const int kind=n>=0?0:s.riemannBoundaryKind[f];
    s.gasPhiRhoE[f]=R(0);
    if(kind==1 || kind==3 || kind==4)return;
    if(o<0 || o>=s.nCells || n>=s.nCells) {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);
        return;
    }
    const int r=n>=0?n:o;
    const R w=n>=0?clampRange(s.faceWeight[f],R(0),R(1)):R(1);
    const R a=R(1)-w;
    const bool mixture=ugkwp::mixtureGasActive(s);
    const R cpO=mixture?s.gasSpecies.heatCapacity[o]:s.gasCp;
    const R cpN=mixture?s.gasSpecies.heatCapacity[r]:s.gasCp;
    const R cvO=cpO-(mixture?s.gasSpecies.gasConstant[o]:s.Rgas);
    const R cvN=cpN-(mixture?s.gasSpecies.gasConstant[r]:s.Rgas);
    const R cv=fmin(cvO,cvN);
    const R mu=ugkwp::gasFaceMolecularViscosity(s,f,o,n);
    const R lambda=gasFaceMolecularConductivity(s,f,o,n,mu);
    R muT=0,lambdaT=0,sst=mu;
    if(s.sstConfigured && kind!=2) {
        const R left=w*s.rho[o]*s.nut[o],right=a*s.rho[r]*s.nut[r];
        muT=left+right;
        lambdaT=(cpO*left+cpN*right)/s.turbulentPrandtl;
        // Bound the blended k and omega coefficients without using old F1.
        const auto& c=s.sstCoefficients;
        const R sigma=fmax(fmax(c.alphaK1,c.alphaK2),fmax(c.alphaOmega1,c.alphaOmega2));
        sst=mu+sigma*muT;
    }
    const R momentum=R(4)/R(3)*(mu+muT);
    const R thermal=(lambda+lambdaT)/cv;
    const R diagonal=fmax(momentum,fmax(thermal,sst))*s.magSf[f]*s.deltaCoeffs[f];
    if(!(cv>0) || !ugkwp::gasFinite(thermal) || !ugkwp::gasFinite(momentum)
        || !ugkwp::gasFinite(sst) || !ugkwp::gasFinite(diagonal) || diagonal<0) {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);
        s.gasPhiRhoE[f]=ugkwp::gasThermoDetail::invalidValue<R>();
        return;
    }
    s.gasPhiRhoE[f]=diagonal;
}

template<class State>
__global__ void chmtDiffusionByCell(State* sp,GPU_OPERATOR_TIME dt,GPU_OPERATOR_REAL factor) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    using R=GPU_OPERATOR_REAL;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=s.nCells)return;
    R volume=s.V[c];
    if(ugkwp::gasMovingGeometry(s)) {
        R oldV,newV;
        bool evaluated=false;
        if(!ugkwp::gasGeometryCellVolumes(s,c,dt,oldV,newV,&evaluated)) {
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidGeometry);
            s.gasFluxPositivityScale[c]=ugkwp::gasThermoDetail::invalidValue<R>();
            return;
        }
        volume=fmin(oldV,newV);
    }
    R sum=0;
    const int start=s.cellPlaneStart[c],count=s.cellPlaneCount[c];
    if(!gasStencilRangeValid(s,c,start,count))return;
    for(int i=0;i<count;++i) {
        const int f=s.cellFaceId[start+i];
        if(!gasStencilFaceIndexValid(s,c,f))return;
        sum+=ugkwp::gasFaceAperture(s,f)*s.gasPhiRhoE[f];
    }
    const R mass=s.rho[c]*ugkwp::gasCellAperture(s,c)*volume;
    // dt*(convective rate/maxCo + diffusive rate/maxDiffusionNumber) <= 1.
    // The existing global reduction and time selector divide by maxCo.
    const R combined=s.gasFluxPositivityScale[c]+factor*R(ugkwp::gasResidentStepDt(s,dt))*sum/mass;
    if(!(mass>0) || !ugkwp::gasFinite(combined) || combined<0) {
        ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidThermodynamics);
        s.gasFluxPositivityScale[c]=ugkwp::gasThermoDetail::invalidValue<R>();
        return;
    }
    s.gasFluxPositivityScale[c]=combined;
}

inline int addDiffusionCourant(Backend& b,GPU_OPERATOR_TIME dt,cudaStream_t stream) {
    if(b.options.maxDiffusionNumber==0)return 0;
    const int cb=b.fixedCellBlockThreads,fb=b.fixedFaceBlockThreads;
    const int nc=(b.nCells+cb-1)/cb,nf=(b.nFaces+fb-1)/fb;
    if(b.hostTurbulenceModel==3) {
        // Reconstruct current viscosity even on the first step after restart.
        recoverSstPrimitivesKernel<<<nc,cb,0,stream>>>(b.deviceState);
        computeGasPrimitiveGradientsKernel<<<nc,cb,0,stream>>>(b.deviceState);
        computeGasEddyViscosityKernel<<<nc,cb,0,stream>>>(b.deviceState);
    }
    chmtDiffusionConductance<<<nf,fb,0,stream>>>(b.deviceState);
    chmtDiffusionByCell<<<nc,cb,0,stream>>>(b.deviceState,dt,
        GPU_OPERATOR_R(b.model.physics.cfl/b.options.maxDiffusionNumber));
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess){setLastError("CHMT diffusion Courant",error);return 1;}
    return 0;
}

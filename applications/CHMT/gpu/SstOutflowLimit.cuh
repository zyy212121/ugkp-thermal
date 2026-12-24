#pragma once
// CHMT only. For the lowRe Euler update, allocate each donor's available
// inventory to its outgoing *shared* fluxes. No incoming transfer is assumed
// available to spend. The receiving cell uses the same limited face value.
template<class R>
__device__ inline R sstOutgoingFraction(R stock,R production,R decay,R floor,
                                        R dt,R volume,R outflow) {
    if(!(outflow>0))return R(1);
    const R diagonal=R(1)+dt*decay;
    const R available=(stock-diagonal*floor)+dt*production;
    const R demand=dt*(outflow/volume);
    if(!ugkwp::gasFinite(available)||!ugkwp::gasFinite(demand))return R(1);
    if(available<=0)return R(0);
    const R reserve=R(1)-R(32)*std::numeric_limits<R>::epsilon();
    if(demand<=available*reserve)return R(1);
    return reserve*(available/demand);
}

template<class State,class R>
__global__ void computeSstOutflowBudget(State* sp,GPU_OPERATOR_TIME stepDt,
                                        R* scales,unsigned long long* counts) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=s.nCells)return;
    scales[c]=scales[s.nCells+c]=R(1);
    const auto dt=ugkwp::gasCellTimeStep(s,c,stepDt);
    const bool moving=ugkwp::gasMovingGeometry(s);
    R oldVolume=s.V[c],newVolume=oldVolume;
    if(moving) {
        bool evaluated=false;
        if(!ugkwp::gasGeometryCellVolumes(s,c,dt,oldVolume,newVolume,&evaluated)) {
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidGeometry);return;
        }
    }
    const int start=s.cellPlaneStart[c],count=s.cellPlaneCount[c];
    if(!gasStencilRangeValid(s,c,start,count))return;
    R outK=0,outOmega=0,volumeFlux=0;
    bool fixedOmega=false;
    const R aperture=ugkwp::gasCellAperture(s,c);
    for(int i=0;i<count;++i) {
        const int f=s.cellFaceId[start+i];
        if(!gasStencilFaceIndexValid(s,c,f))return;
        const R sign=s.faceOwner[f]==c?R(1):R(-1);
        const R weight=sign*ugkwp::gasFaceAperture(s,f)/aperture;
        outK+=fmax(weight*s.sstPhiRhoK[f],R(0));
        outOmega+=fmax(weight*s.sstPhiRhoOmega[f],R(0));
        R volumeRate=s.gasPhiRho[f]/sstFaceDensity(s,f);
        if(moving) {
            ugkwp::GasFaceFrame<R> frame;
            bool evaluated=false;
            if(!ugkwp::gasGeometryFaceFrame(s,f,dt,frame,&evaluated)) {
                ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidGeometry);return;
            }
            volumeRate+=frame.meshVolumeRate;
        }
        volumeFlux+=sign*volumeRate;
        fixedOmega|=f>=s.nInternalFaces&&s.riemannBoundaryKind[f]==2;
    }
    // Match SstSourceAdvance.inc, including implicit destruction. On a moving
    // cell the published floor is multiplied by oldVolume/newVolume.
    const R divU=volumeFlux/clampMin(oldVolume,OfSmall);
    R sourceK=0,sourceOmega=0,decayK=0,decayOmega=0;
    if(!sstSourceTermsForCell(s,c,divU,sourceK,sourceOmega,decayK,decayOmega))return;
    const R rho=clampMin(s.rho[c],s.rhoMin);
    const R scaleK=sstOutgoingFraction(s.rhoK[c],sourceK,decayK,
        rho*s.sstKMin,R(dt),oldVolume,outK);
    const R scaleOmega=fixedOmega?R(1):sstOutgoingFraction(s.rhoOmega[c],sourceOmega,decayOmega,
        rho*s.sstOmegaMin,R(dt),oldVolume,outOmega);
    scales[c]=scaleK;scales[s.nCells+c]=scaleOmega;
    if(scaleK<R(1))atomicAdd(counts,1ULL);
    if(scaleOmega<R(1))atomicAdd(counts+1,1ULL);
}

template<class State,class R>
__global__ void limitSstDonorFluxes(State* sp,const R* scales) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    const int f=blockIdx.x*blockDim.x+threadIdx.x;
    if(f>=s.nFaces)return;
    const int o=s.faceOwner[f],n=coupledFaceNeighbour(s,f);
    if(o<0 || o>=s.nCells || n>=s.nCells) {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidStorage);return;
    }
    const int kd=s.sstPhiRhoK[f]>0?o:n,od=s.sstPhiRhoOmega[f]>0?o:n;
    if(kd>=0)s.sstPhiRhoK[f]*=scales[kd];
    if(od>=0)s.sstPhiRhoOmega[f]*=scales[s.nCells+od];
}

inline int limitSstFaceOutflow(Backend& b,GPU_OPERATOR_TIME dt) {
    if(!b.options.limitSstOutflow)return 0;
    if(b.sstOutflowScale.size()!=2*std::size_t(b.nCells)) {
        setLastErrorText("CHMT SST limiter topology changed");return 1;
    }
    const int cb=b.fixedCellBlockThreads,fb=b.fixedFaceBlockThreads;
    const int nc=(b.nCells+cb-1)/cb,nf=(b.nFaces+fb-1)/fb;
    auto stream=b.gasCaptureStream;
    if(b.hasPeriodicFaces)
        enforcePeriodicSstFluxAntisymmetryKernel<<<nf,fb,0,stream>>>(b.deviceState);
    computeSstOutflowBudget<<<nc,cb,0,stream>>>(b.deviceState,dt,
        b.sstOutflowScale.data(),b.sstOutflowCounts.data());
    limitSstDonorFluxes<<<nf,fb,0,stream>>>(b.deviceState,b.sstOutflowScale.data());
    const auto error=cudaGetLastError();
    if(error!=cudaSuccess){setLastError("CHMT SST outflow limiter",error);return 1;}
    return 0;
}

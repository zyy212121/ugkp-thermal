CHMT_HD inline PhysicalReal boundSurfaceWithdrawal(PhysicalReal factor,PhysicalReal inventory,
    PhysicalReal fixedRate,PhysicalReal demand,PhysicalReal dt){
    if constexpr(std::is_same_v<PhysicalReal,double>)
        inventory*=1-64*std::numeric_limits<PhysicalReal>::epsilon();
    const PhysicalReal available=maxValue(PhysicalReal(0),inventory-dt*fixedRate);
    if(available==0)return 0;
    const PhysicalReal withdrawal=dt*demand;
    if(withdrawal<=available)return factor;
    return minValue(factor,available/withdrawal);
}

__global__ void boundSurfaceProgressKernel(const SharedGasDeviceView* state,
    const int* cells,int cellCount,const int* faceSlot,const CoupledSurfaceInput* geometry,const WallFaceSample* program,
    int count,GasWallProgramPosition position,Real dt,bool transportReady,PhysicalReal* progress,
    const CoupledGasInterval* interval=nullptr,int stage=0){
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    position=coupledGasPosition(interval,stage,position);
    dt=ugkwp::gasResidentStepDt(*state,dt);
    const auto& v=*state;const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=cellCount)return;const int cell=cells[index];
    PhysicalReal demand[Ns]{},other[Ns]{},demandMass=0,otherMass=0;
    const PhysicalReal phase=ugkwp::gasCellAperture(v,cell);
    const PhysicalReal volume=v.gasGeometry.enabled?PhysicalReal(v.gasGeometry.oldVolume[cell]):v.V[cell];
    for(int j=0;j<v.cellPlaneCount[cell];++j){
        const int f=v.cellFaceId[v.cellPlaneStart[cell]+j];const int slot=faceSlot[f];
        if(slot>=0){
            const auto w=sampleResidentGasWallFace(program,count,position,slot);
            const PhysicalReal area=geometry[slot].area;
            PhysicalReal netMass=0,sweepMass=0;
            for(int k=0;k<Ns;++k){
                const PhysicalReal sweep=w.poreSweepRate[k];
                const PhysicalReal net=w.speciesRate[k]+(w.poreRate[k]-sweep);
                netMass+=net;sweepMass+=sweep;
                demand[k]+=area*maxValue(PhysicalReal(0),-net);
                other[k]+=area*maxValue(PhysicalReal(0),-sweep);
            }
            demandMass+=area*maxValue(PhysicalReal(0),-netMass);
            otherMass+=area*maxValue(PhysicalReal(0),-sweepMass);
        }else if(transportReady){
            const PhysicalReal sign=v.faceOwner[f]==cell?1:-1;
            const Real opening=ugkwp::gasFaceAperture(v,f);
            otherMass+=opening*maxValue(0,sign*v.gasPhiRho[f]);
            for(int k=0;k<Ns;++k)other[k]+=opening*maxValue(0,sign*v.gasSpecies.flux[k*v.nFaces+f]);
        }
    }
    PhysicalReal factor=1;
    for(int k=0;k<Ns;++k)if(demand[k]>0&&dt>0){
        const PhysicalReal inventory=phase*v.gasSpecies.rho[k*v.nCells+cell]*volume;
        factor=boundSurfaceWithdrawal(factor,inventory,other[k],demand[k],PhysicalReal(dt));
    }
    if(demandMass>0&&dt>0){
        const PhysicalReal inventory=phase*maxValue(0,v.rho[cell]-v.rhoMin)*volume;
        factor=boundSurfaceWithdrawal(factor,inventory,otherMass,demandMass,PhysicalReal(dt));
    }
    progress[cell]=factor;
}

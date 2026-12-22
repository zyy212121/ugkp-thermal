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

struct SurfaceProgress {
    PhysicalReal factor;
    PhysicalReal spare[Ns],reference[Ns];
    ugkwp::gaswall::SuctionCapacity<PhysicalReal,Ns> capacity;
    __device__ void publish(PhysicalReal scale,const PhysicalReal* room){
        factor=scale;
        for(int s=0;s<Ns;++s)spare[s]=room[s];
    }
};
__global__ void boundSurfaceProgressKernel(const SharedGasDeviceView* state,
    const int* cells,int cellCount,const int* faceSlot,const CoupledSurfaceInput* geometry,const WallFaceSample* program,
    int count,GasWallProgramPosition position,Real dt,bool transportReady,SurfaceProgress* progress,
    const CoupledGasInterval* interval=nullptr,int stage=0){
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    position=coupledGasPosition(interval,stage,position);
    dt=ugkwp::gasResidentStepDt(*state,dt);
    const auto& v=*state;const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=cellCount)return;const int cell=cells[index];
    int single=-1;PhysicalReal coupledArea=0;bool suction=false;
    PhysicalReal demand[Ns]{},other[Ns]{},demandMass=0,otherMass=0;
    const PhysicalReal phase=ugkwp::gasCellAperture(v,cell);
    const PhysicalReal volume=v.gasGeometry.enabled?PhysicalReal(v.gasGeometry.oldVolume[cell]):v.V[cell];
    for(int j=0;j<v.cellPlaneCount[cell];++j){
        const int f=v.cellFaceId[v.cellPlaneStart[cell]+j];const int slot=faceSlot[f];
        if(slot>=0){
            const auto w=sampleResidentGasWallFace(program,count,position,slot);
            const PhysicalReal area=geometry[slot].area;
            single=single==-1?slot:-2;
            coupledArea+=area;
            PhysicalReal netMass=0,sweepMass=0,poreMass=0;
            for(int k=0;k<Ns;++k){
                const PhysicalReal sweep=w.poreSweepRate[k];
                const PhysicalReal net=w.speciesRate[k]+(w.poreRate[k]-sweep);
                netMass+=net;sweepMass+=sweep;poreMass+=w.poreRate[k]-sweep;
                demand[k]+=area*maxValue(PhysicalReal(0),-net);
                other[k]+=area*maxValue(PhysicalReal(0),-sweep);
            }
            suction=suction||(poreMass<0&&netMass+sweepMass<0);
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
    PhysicalReal room[Ns]{};
    if(suction&&Ns>1&&coupledArea>0&&dt>0){
        for(int k=0;k<Ns;++k){
            PhysicalReal inventory=phase*v.gasSpecies.rho[k*v.nCells+cell]*volume;
            if constexpr(std::is_same_v<PhysicalReal,double>)inventory*=1-64*std::numeric_limits<PhysicalReal>::epsilon();
            const PhysicalReal spare=inventory-PhysicalReal(dt)*(other[k]+factor*demand[k]);
            if(spare>0)room[k]=(spare/PhysicalReal(dt))/coupledArea;
        }
    }
    if(single>=0)progress[single].publish(factor,room);
    else if(single==-2)for(int j=0;j<v.cellPlaneCount[cell];++j){
        const int slot=faceSlot[v.cellFaceId[v.cellPlaneStart[cell]+j]];
        if(slot>=0)progress[slot].publish(factor,room);
    }
}

template<class Input,class Layer>
__device__ inline bool preparePoreResponse(Input& in,SurfaceProgress* available,const WallFaceSample& w,
    Real ratio,bool eligible,const Layer* prior){
    PhysicalReal darcy=0,mass=0;
    for(int k=0;k<Ns;++k){
        darcy+=w.poreRate[k]-w.poreSweepRate[k];
        mass+=in.massFlux[k];
    }
    const bool active=Ns>1&&eligible&&available&&darcy<0&&mass<0;
    if(!active){
        const bool wasActive=in.suctionCapacity!=nullptr;
        in.suctionReference=nullptr;in.suctionCapacity=nullptr;in.suctionDiffusiveLoss=0;
        return wasActive;
    }
    auto& cap=available->capacity;
    const PhysicalReal loss=mass-PhysicalReal(darcy*ratio);
    constexpr PhysicalReal margin=(32+4*Ns)*std::numeric_limits<PhysicalReal>::epsilon();
    const auto magnitude=[](PhysicalReal x){return x<0?-x:x;};
    bool dirty=!prior||in.suctionCapacity!=&cap||in.suctionReference!=available->reference||in.suctionDiffusiveLoss!=loss;
    bool changed=false;
    ugkwp::gaswall::SuctionCapacity<PhysicalReal,Ns> next;
    for(int k=0;k<Ns;++k){
        const PhysicalReal advected=w.poreRate[k]-w.poreSweepRate[k];
        const PhysicalReal release=maxValue(PhysicalReal(0),-advected);
        const PhysicalReal consume=available->spare[k]+maxValue(PhysicalReal(0),advected+w.speciesRate[k]);
        const PhysicalReal rounding=margin*(magnitude(w.poreRate[k])+magnitude(w.poreSweepRate[k])
            +magnitude(w.speciesRate[k])+minValue(available->spare[k],-darcy));
        const PhysicalReal plus=PhysicalReal(maxValue(PhysicalReal(0),release-rounding)*ratio);
        const PhysicalReal minus=PhysicalReal(maxValue(PhysicalReal(0),minValue(consume,-darcy)-rounding)*ratio);
        dirty=dirty||available->reference[k]!=w.poreReference[k];
        if(!dirty)changed=changed||cap.increase[k]!=plus||cap.decrease[k]!=minus;
        available->reference[k]=w.poreReference[k];
        next.increase[k]=plus;next.decrease[k]=minus;
    }
    if(dirty)cap=next;
    else if(changed){
        using namespace ugkwp::gaswall::detail;
        LayerContext<PhysicalReal,Ns> ctx{};
        ctx.dependent=wallDependentSpecies(in.matching);
        ctx.mass=mass;
        for(int k=0,j=0;k<Ns;++k)if(k!=ctx.dependent)ctx.independent[j++]=k;
        const auto* trace=prior->traceMassFraction;
        const auto old=suctionResponse<false>(in,ctx,trace);
        cap=next;
        PhysicalReal rest=0;
        const auto slope=suctionResponse<false>(in,ctx,trace,&rest);
        dirty=old!=slope;
        for(int k=0;k<Ns;++k){
            const auto change=k==ctx.dependent?rest:trace[k]-in.suctionReference[k];
            dirty=dirty||std::fma(slope,change,in.massFlux[k])!=prior->wallSpeciesFlux[k];
        }
    }
    in.suctionReference=available->reference;in.suctionCapacity=&cap;
    in.suctionDiffusiveLoss=loss;
    return dirty;
}

template<class Input,class Layer>
__device__ inline void acceptPoreResponse(GasWallInput& input,WallFaceSample& accepted,
    const Input& in,const Layer& layer){
    const Real inverse=Real(input.gasArea)/input.area;
    for(int k=0;k<Ns;++k){
        const Real change=(Real(layer.wallSpeciesFlux[k])-in.massFlux[k])*inverse;
        accepted.poreRate[k]=input.poreRate[k]=PhysicalReal(input.poreRate[k]+change);
    }
    input.preparedSuction=true;
}

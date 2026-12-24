namespace implicitWindowGpu {
using namespace implicitMaterial;
using ugkp::diagnostics::hasFatal;

struct IterationView {
    MaterialMeshView mesh;
    MaterialTransportWorkspace transport;
    const PhysicsConfig* physics;
    const SolidQ* base;
    SolidQ* state;
    const Real* baseVolumes;
    const Real* swept;
    const PhysicalReal* nativeVolume;
    const MaterialWindowCell* exchange;
    const PhysicalReal* mechanicalFraction;
    const MaterialInventoryCarry* committedCarry;
    MaterialInventoryCarry* trialCarry;
    const int* incidentOffsets;
    const int* incident;
    const int* orderedFaces;
    const int* conductionFace;
    Face* faces;
    int faceCount;
    Amount* fixedMass;
    Amount* mass;
    ImplicitWindowStorage::CellTransfers* transfers;
    EnergyReal* fixedEnergy;
    EnergyReal* target;
    EnergyReal* conducted;
    PhysicalReal* temperature;
    PhysicalReal* temperatureOffset;
    PhysicalReal* temperatureOffsetLow;
    GpuReal* solutionLow;
    CaloricOffset* conservativeOffset;
    EnergyReal* referenceEnergy;
    CaloricOffset* storageChange;
    PhysicalReal referenceTemperature;
    MaterialCaloric* caloric;
    CellThermal* thermal;
    GpuReal* capacity;
    GpuReal* source;
    GpuReal* conductivity;
    ImplicitWindowMetrics* cellMetrics;
    ImplicitWindowMetrics* faceMetrics;
    const ImplicitWindowControls* controls;
    ImplicitWindowReport* report;
    DeviceContext* diagnostics;
};

__global__ void startCells(IterationView v){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=v.mesh.cells||v.report->initialized||hasFatal(v.diagnostics))return;
    const auto& q=v.base[c];const auto& exchange=v.exchange[c];Amount fixed;
    for(int k=0;k<Nc+Ns;++k){
        const PhysicalReal before=k<Nc?q.condensed[k]:q.pore[k-Nc];
        auto received=exchange.mass[k];received.add(before);const PhysicalReal after=received.value();
        const PhysicalReal roundoff=PhysicalReal(8)*std::numeric_limits<PhysicalReal>::epsilon()*absValue(before);
        if(!finite(after)||after<-maxValue(roundoff,PhysicalReal(v.physics->tolerances.absoluteMass))){
            fail(v.diagnostics,38521,EntityKind::Cell,c,after,k);return;
        }
        fixed[k]=maxValue(PhysicalReal(0),after);
    }
    const PhysicalReal retained=v.mechanicalFraction?PhysicalReal(1)-v.mechanicalFraction[c]:PhysicalReal(1);
    for(int r=0;r<Nr;++r)fixed[Nc+Ns+r]=q.progress[r]*retained;
    auto energy=exchange.energy;
    if(v.committedCarry)energy.add(v.committedCarry[c].energy);
    energy.add(q.energy);
    MaterialPrimitive initial;
    if(!finite(energy.value())||!recoverMaterial(q,PhysicalReal(v.baseVolumes[c]),*v.physics,initial)){
        fail(v.diagnostics,38521,EntityKind::Cell,c,energy.value());return;
    }
    MaterialCaloric law;bool numerical=true;
    const auto origin=v.referenceTemperature;
    if(makeMaterialCaloric(q,*v.physics,law,numerical)!=MaterialCaloricCode::Success){
        fail(v.diagnostics,38521,EntityKind::Cell,c,q.energy);return;
    }
    const EnergyReal reference=energyAtReference(q,*v.physics,caloricReference(law,origin));
    CaloricOffset offset;
    if(!recoverCaloricOffset(law,origin,reference,q.energy,*v.physics,c,CaloricOffset{initial.temperature,initial.temperatureLow}.shifted(-origin),offset)){
        fail(v.diagnostics,38521,EntityKind::Cell,c,q.energy);return;
    }
    v.fixedMass[c]=fixed;v.fixedEnergy[c]=energy.value();v.temperature[c]=offset.shifted(origin).high;
    v.temperatureOffset[c]=offset.high;v.temperatureOffsetLow[c]=offset.low;v.conservativeOffset[c]=offset;
    v.transfers[c]={};v.conducted[c]=0;
}

__global__ void clearFaces(Face* faces,int n,const ImplicitWindowReport* report){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;
    if(f>=n||report->initialized)return;
    const auto& old=faces[f];faces[f]=Face{old.left,old.right,old.geometry};
}

__global__ void startLoop(ImplicitWindowReport* report,const DeviceContext* diagnostics,cudaGraphConditionalHandle loop){
    if(blockIdx.x||threadIdx.x)return;
    report->initialized=true;report->capacity=false;
    cudaGraphSetConditional(loop,!report->complete&&!hasFatal(diagnostics));
}

__global__ void selectIteration(const ImplicitWindowReport* report,const DeviceContext* diagnostics,
    bool prepare,cudaGraphConditionalHandle allowed){
    if(!blockIdx.x&&!threadIdx.x)cudaGraphSetConditional(allowed,!hasFatal(diagnostics)
        &&(prepare?!report->linearPrepared:report->linearPrepared&&report->requiresLinearSolve));
}

__global__ void reconstructCells(IterationView v,bool transport,bool reactions){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    v.temperature[c]=CaloricOffset{v.temperatureOffset[c],v.temperatureOffsetLow[c]}.shifted(v.referenceTemperature).high;
    auto mass=v.fixedMass[c];
    if(transport)for(int i=v.incidentOffsets[c];i<v.incidentOffsets[c+1];++i){
        const auto& f=v.faces[v.incident[i]];
        if(f.left==c){
            for(int k=0;k<components;++k)mass[k]-=f.transfer[k];
        }else{
            for(int k=0;k<components;++k)mass[k]+=f.transfer[k];
        }
    }
    if(reactions)for(int r=0;r<v.physics->nReactions;++r)
        applyExtent(mass,v.physics->reactions[r],r,v.transfers[c].extents[r]);
    // The existing face coloring gives each cell a single writer per
    // color. Accumulate accepted volumes with mass, without atomics or
    // another face gather, and reset between nonlinear trials.
    if(transport)v.transfers[c].sweep={};
    v.mass[c]=mass;v.cellMetrics[c]={};
}

// Rebuild from final signed transfers, never from color-by-color rounded cell updates.
// Each nonlinear trial starts at the accepted low part. Only commit advances it.
__device__ inline void reconstructDryInventory(IterationView v,int c,bool transport,bool reactions){
    Real delta[Nc];
    for(int k=0;k<Nc;++k)delta[k]=Real(v.committedCarry[c].low[k])+Real(v.exchange[c].mass[k].value());
    if(transport)for(int j=v.incidentOffsets[c];j<v.incidentOffsets[c+1];++j){
        const auto& f=v.faces[v.incident[j]];
        for(int k=0;k<Nc;++k)delta[k]+=f.left==c?-Real(f.transfer[k]):Real(f.transfer[k]);
    }
    if(reactions)for(int r=0;r<v.physics->nReactions;++r)
        for(int k=0;k<Nc;++k)delta[k]+=Real(v.transfers[c].extents[r])*v.physics->reactions[r].condensedNu[k];
    for(int k=0;k<Nc;++k){
        const Real before=v.base[c].condensed[k];
        const auto rounded=PhysicalReal(before+delta[k]);
        v.mass[c][k]=rounded;
        v.trialCarry[c].low[k]=rounded>0?PhysicalReal((before-Real(rounded))+delta[k]):PhysicalReal(0);
    }
}

template<bool CorrectDry,bool FluxPredictor=false>
__global__ void prepareState(IterationView v,bool transport,bool reactions){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    if constexpr(CorrectDry)reconstructDryInventory(v,c,transport,reactions);
    if(prepareCell<FluxPredictor>(v.mass[c],v.fixedMass[c],v.temperature[c],v.mesh.volumes[c],v.baseVolumes[c],*v.physics,
        v.base[c],v.state[c],v.caloric[c],v.transport.primitive[c],c,
        CorrectDry?v.committedCarry+c:nullptr,CorrectDry?v.trialCarry+c:nullptr,v.transfers[c].sweep)){
        fail(v.diagnostics,38521,EntityKind::Cell,c,v.temperature[c]);return;
    }
    if constexpr(FluxPredictor){
        // Pressure recovery will replace this when the porous model is active.
        v.transport.poreVelocity[c]={};
        return;
    }
    auto& q=v.state[c];const auto& law=v.caloric[c];auto& primitive=v.transport.primitive[c];
    const auto origin=v.referenceTemperature;
    v.referenceEnergy[c]=energyAtReference(q,*v.physics,caloricReference(law,origin));
    auto& thermal=v.thermal[c];
    v.storageChange[c]=caloricEnergySpan(law,origin,{v.temperatureOffset[c],v.temperatureOffsetLow[c]},thermal.capacity);
    thermal.anchor=v.storageChange[c].shifted(v.referenceEnergy[c]).high;
    q.energy=thermal.anchor;
    if(!finite(q.energy)||!(thermal.capacity>0)||!finite(thermal.capacity)||!(primitive.temperature>0)){
        fail(v.diagnostics,38521,EntityKind::Cell,c,q.energy);return;
    }
    primitive.pressure*=v.temperature[c]/primitive.temperature;
    primitive.temperature=v.temperature[c];
    primitive.temperatureLow=CaloricOffset{v.temperatureOffset[c],v.temperatureOffsetLow[c]}.shifted(origin).low;
}

__global__ void porePressure(IterationView v){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    const auto error=materialTransport::pressureCell(v.mesh,*v.physics,c,v.transport);
    if(error!=MaterialTransportError::None)fail(v.diagnostics,38522,EntityKind::Cell,c,int(error));
}

__device__ bool activeFace(const Face& face,const Real* swept){
    return face.right>=0||(swept&&swept[face.geometry]!=0);
}

template<bool PhysicalTransport>
__global__ void transportRates(IterationView v){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=v.faceCount||hasFatal(v.diagnostics))return;
    const auto& face=v.faces[f];
    if(!activeFace(face,v.swept))return;
    const int slot=face.geometry;
    v.transport.splitFlux[slot]={};
    const auto error=materialTransport::face<PhysicalTransport>(v.mesh,v.state,*v.physics,v.swept,v.controls->dt,slot,v.transport);
    if(error!=MaterialTransportError::None)fail(v.diagnostics,38522,EntityKind::Face,slot,int(error));
}

__global__ void massColor(IterationView v,int first,int count,bool darcy,bool diffusion){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count||hasFatal(v.diagnostics))return;
    const int slot=v.orderedFaces[first+i];
    auto& f=v.faces[slot];const int physical=f.geometry;
    auto& metrics=v.faceMetrics[slot];metrics={};
    if(!activeFace(f,v.swept))return;
    PhysicalReal spacing=0,area=0;
    if(f.right>=0&&(darcy||diffusion)){
        const auto normal=v.mesh.areaVectors[physical];
        const auto distance=v.mesh.neighbour[physical]>=0
            ?v.mesh.cellCentres[f.right]-v.mesh.cellCentres[f.left]
            :v.mesh.cellCentres[f.right]-v.mesh.cellCentres[f.left]
                +v.mesh.faceCentres[physical]-v.mesh.faceCentres[v.mesh.periodicPartner[physical]];
        spacing=PhysicalReal(dot(distance,normalized(normal)));area=PhysicalReal(mag(normal));
    }
    if(updateMass(f,v.mass[f.left],f.right>=0?&v.mass[f.right]:nullptr,v.mesh.volumes,*v.physics,
        v.transport.primitive,v.transport.faceFlux[physical],v.transport.splitFlux[physical],
        v.transport.faceDiffusionLossLeft[physical]+v.transport.faceDiffusionLossRight[physical],spacing,area,
        v.swept?v.swept[physical]:Real(0),v.controls->dt,darcy,diffusion,metrics.mass,
        v.transfers[f.left].sweep,f.right>=0?&v.transfers[f.right].sweep:nullptr))
        fail(v.diagnostics,38523,EntityKind::Face,physical);
}

__global__ void reactCells(IterationView v){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    if(!constitutive::updateReactions(v.mass[c],v.transfers[c].extents,PhysicalReal(v.mesh.volumes[c]),v.temperature[c],
        *v.physics,v.controls->dt,v.cellMetrics[c].mass))
        fail(v.diagnostics,38524,EntityKind::Cell,c);
}

__device__ inline EnergyReal poreGravityWork(IterationView v,int c){
    PhysicalReal poreMass=0;
    for(int s=0;s<Ns;++s)poreMass+=v.state[c].pore[s];
    return EnergyReal(v.controls->dt)*EnergyReal(poreMass)
        *EnergyReal(dot(v.physics->gravity,v.transport.poreVelocity[c]));
}

__global__ void thermalCells(IterationView v,bool transport){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    const bool coolingLimit=transport&&v.incidentOffsets[c]!=v.incidentOffsets[c+1];
    if(!setThermalBounds(v.caloric[c],v.temperature[c],v.thermal[c],coolingLimit)){
        fail(v.diagnostics,38525,EntityKind::Cell,c,v.temperature[c]);return;
    }
    auto target=v.fixedEnergy[c];
    if(transport){
        target+=poreGravityWork(v,c);
        for(int i=v.incidentOffsets[c];i<v.incidentOffsets[c+1];++i){
            const auto& f=v.faces[v.incident[i]];
            if(f.left==c)target-=f.energy;else target+=f.energy;
        }
    }
    v.target[c]=target;
}

__global__ void energyColor(IterationView v,int first,int count){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count||hasFatal(v.diagnostics))return;
    auto& f=v.faces[v.orderedFaces[first+i]];
    if(!activeFace(f,v.swept))return;
    if(updateEnergy(f,*v.physics,v.temperature,v.thermal,v.conducted,v.target))
        fail(v.diagnostics,38525,EntityKind::Face,f.geometry);
}

__global__ void coefficients(IterationView v,GpuReal* solution){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    const auto& thermal=v.thermal[c];const EnergyReal volume=v.nativeVolume[c];
    v.capacity[c]=thermal.capacity/volume;v.conductivity[c]=v.transport.primitive[c].conductivity;
    v.source[c]=0;solution[c]=v.temperatureOffset[c];
}

// signed power is outward for the owner. Boundary reporting excludes periodic faces.
struct ConductionPowers {
    const GpuReal* flux;
    const int* slot;
    __device__ GpuReal operator[](int face)const{const int s=slot[face];return s<0?GpuReal(0):flux[s];}
};
__device__ inline EnergyReal inwardConduction(IterationView v,int cell,const GpuReal* flux,
    EnergyReal interval,EnergyReal* boundary=nullptr){
    return ugkp::thermal::energyBalance::cellInwardHeat(v.mesh.cellFaceOffsets[cell],
        v.mesh.cellFaceOffsets[cell+1],v.mesh.cellFaces,v.mesh.cellFaceSigns,ConductionPowers{flux,v.conductionFace},interval,
        [&](int face,EnergyReal heat){
            if(boundary&&v.mesh.neighbour[face]<0&&v.mesh.boundaryKind[face]!=BoundaryKind::Periodic)
                *boundary+=heat;
            return heat;
        });
}

__device__ inline EnergyReal cellEnergyTolerance(const ImplicitWindowControls& controls,
    EnergyReal target,EnergyReal conducted){
    const EnergyReal rounding=EnergyReal(8)*std::numeric_limits<EnergyReal>::epsilon()
        *maxValue(absValue(target+conducted),absValue(target));
    return controls.absolute+controls.relative*maxValue(EnergyReal(1),absValue(conducted))+rounding;
}

__global__ void restoreTemperatureOffset(IterationView v,GpuReal* solution){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    ugkp::gpu::CompensatedField<GpuReal> trial{solution,v.solutionLow};
    auto offset=trial.get(c);offset.add({v.temperatureOffset[c],v.temperatureOffsetLow[c]});
    trial.set(c,offset);
}

// The colored updates change a large absolute cell inventory in small increments.
// Recombine only the accepted face values, then retain the rounding error on device.
__device__ inline EnergyReal energyWithCarry(IterationView v,int c,Real base,Real delta){
    const EnergyReal high=EnergyReal(base+delta);
    v.trialCarry[c].energy=EnergyReal((base-Real(high))+delta);
    return high;
}
__device__ inline void rebuildThermalTarget(IterationView v,int c,bool transport){
    Real delta=Real(v.committedCarry[c].energy)+Real(v.exchange[c].energy.value());
    if(transport){
        delta+=poreGravityWork(v,c);
        for(int i=v.incidentOffsets[c];i<v.incidentOffsets[c+1];++i){
            const auto& f=v.faces[v.incident[i]];
            delta+=f.left==c?-Real(f.energy):Real(f.energy);
        }
    }
    v.target[c]=energyWithCarry(v,c,v.base[c].energy,delta);
}

__global__ void recoverConservativeEnergy(IterationView v,const GpuReal* solution,const GpuReal* flux){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=v.mesh.cells||hasFatal(v.diagnostics))return;
    const CaloricOffset solvedOffset{solution[c],v.solutionLow[c]};
    const PhysicalReal solved=solvedOffset.shifted(v.referenceTemperature).high;
    if(!finite(solved)||solved<=0){fail(v.diagnostics,38526,EntityKind::Cell,c,solved);return;}
    const EnergyReal dt=EnergyReal(v.controls->dt);
    EnergyReal boundary=0;
    const EnergyReal conducted=inwardConduction(v,c,flux,dt,&boundary);
    v.conducted[c]=conducted;
    const EnergyReal target=v.target[c];
    const EnergyReal energy=v.committedCarry
        ?energyWithCarry(v,c,target,Real(v.trialCarry[c].energy)+Real(conducted))
        :target+conducted;
    auto& q=v.state[c];q.energy=energy;
    EnergyReal capacity=0;
    const auto span=caloricEnergySpan(v.caloric[c],v.referenceTemperature,solvedOffset,capacity);
    const EnergyReal expected=span.shifted(v.referenceEnergy[c]).high;
    CaloricOffset recoveredOffset;
    if(!(capacity>0)||!finite(expected)||!recoverCaloricOffset(v.caloric[c],v.referenceTemperature,v.referenceEnergy[c],energy,
        *v.physics,c,solvedOffset,recoveredOffset)){
        fail(v.diagnostics,38526,EntityKind::Cell,c,energy);return;
    }
    const PhysicalReal recovered=recoveredOffset.shifted(v.referenceTemperature).high;
    if(!finite(recovered)||recovered<=0){fail(v.diagnostics,38526,EntityKind::Cell,c,recovered);return;}
    const EnergyReal defect=absValue(ugkp::thermal::energyBalance::residual(
        span,CaloricOffset{target,0}.shifted(-v.referenceEnergy[c]),CaloricOffset{conducted,0}).high);
    if(!finite(defect)){fail(v.diagnostics,38526,EntityKind::Cell,c,defect);return;}
    const EnergyReal threshold=cellEnergyTolerance(*v.controls,target,conducted);
    auto& metrics=v.cellMetrics[c];
    metrics.energy=defect/maxValue(threshold,std::numeric_limits<EnergyReal>::min());
    metrics.change=absValue(recoveredOffset.minus(v.conservativeOffset[c]).high)/maxValue(PhysicalReal(1),absValue(recovered));
    metrics.boundary=boundary;
    // Reassemble the nonlinear equation at the validated linear trial.
    // The separately recovered state carries the conservative energy to the application.
    v.temperatureOffset[c]=solvedOffset.high;v.temperatureOffsetLow[c]=solvedOffset.low;
    v.conservativeOffset[c]=recoveredOffset;
    v.temperature[c]=recovered;
}

__global__ void checkEnergyFaces(IterationView v){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=v.faceCount||hasFatal(v.diagnostics))return;
    const auto& face=v.faces[f];
    if(!activeFace(face,v.swept))return;
    const auto& controls=*v.controls;auto& metrics=v.faceMetrics[f];
    if(!checkFaceEnergy(face,*v.physics,v.temperature,v.state,controls.absolute,controls.relative,metrics.energy)){
        fail(v.diagnostics,38525,EntityKind::Face,face.geometry);return;
    }
    if(face.right<0)metrics.boundary=-face.energy;
}

__device__ void merge(ImplicitWindowMetrics& a,const ImplicitWindowMetrics& b){
    a.mass=maxValue(a.mass,b.mass);a.change=maxValue(a.change,b.change);
    a.cellEnergy=maxValue(a.cellEnergy,b.cellEnergy);
    a.energy=maxValue(a.energy,b.energy);a.boundary+=b.boundary;
    a.linearRelativeTolerance=minValue(a.linearRelativeTolerance,b.linearRelativeTolerance);
}
__device__ void reduceBlock(ImplicitWindowMetrics value,ImplicitWindowMetrics* result){
    extern __shared__ __align__(16) unsigned char scratch[];
    auto* shared=reinterpret_cast<ImplicitWindowMetrics*>(scratch);
    shared[threadIdx.x]=value;__syncthreads();
    for(int active=blockDim.x;active>1;active=(active+1)/2){
        const int stride=(active+1)/2;
        if(threadIdx.x<active-stride)merge(shared[threadIdx.x],shared[threadIdx.x+stride]);
        __syncthreads();
    }
    if(!threadIdx.x)*result=shared[0];
}

__global__ void assembleTemperatureIncrement(IterationView v,GpuReal* solution,const GpuReal* flux,
    ImplicitWindowMetrics* parts,bool transport){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    ImplicitWindowMetrics part;
    if(c<v.mesh.cells&&!hasFatal(v.diagnostics)){
        const auto& controls=*v.controls;
        if(v.committedCarry)rebuildThermalTarget(v,c,transport);
        const EnergyReal dt=controls.dt,target=v.target[c];
        const EnergyReal conducted=inwardConduction(v,c,flux,dt);
        const EnergyReal defect=ugkp::thermal::energyBalance::residual(
            v.storageChange[c],CaloricOffset{target,0}.shifted(-v.referenceEnergy[c]),CaloricOffset{conducted,0}).high;
        const EnergyReal threshold=cellEnergyTolerance(controls,target,conducted);
        // For a zero initial increment the exact initial linear residual is its complete RHS.
        solution[c]=0;v.solutionLow[c]=0;
        v.source[c]=-defect/dt;
        if(!finite(v.source[c])||!finite(threshold)){
            fail(v.diagnostics,38527,EntityKind::Cell,c,defect);
        }else{
            const EnergyReal budget=minValue(EnergyReal(1),controls.linearFraction)*threshold;
            const EnergyReal magnitude=absValue(defect);
            if(magnitude>budget)part.linearRelativeTolerance=budget/magnitude;
        }
    }
    reduceBlock(part,parts+blockIdx.x);
}

__global__ void prepareLinear(IterationView v,ImplicitWindowMetrics* parts,int n,
    ImplicitWindowMetrics* total,ugkp::gpu::ConjugateGradientControls* linear){
    ImplicitWindowMetrics value;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)merge(value,parts[i]);
    reduceBlock(value,total);__syncthreads();
    if(threadIdx.x)return;
    *linear=v.controls->linear;
    linear->tolerance=std::numeric_limits<EnergyReal>::min();
    linear->relativeTolerance=total->linearRelativeTolerance;
    v.report->requiresLinearSolve=linear->relativeTolerance<1;
    v.report->linearPrepared=true;
}

__global__ void resultParts(IterationView v,ImplicitWindowMetrics* parts){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    ImplicitWindowMetrics result;
    if(i<v.mesh.cells){result=v.cellMetrics[i];result.cellEnergy=result.energy;}
    if(i<v.faceCount)merge(result,v.faceMetrics[i]);
    reduceBlock(result,parts+blockIdx.x);
}

__global__ void finishIteration(IterationView v,const ImplicitWindowMetrics* parts,int n,ImplicitWindowMetrics* total,
    const ugkp::gpu::ConjugateGradientReport* linear){
    if(hasFatal(v.diagnostics))return;
    ImplicitWindowMetrics value;
    for(int i=threadIdx.x;i<n;i+=blockDim.x)merge(value,parts[i]);
    reduceBlock(value,total);__syncthreads();if(threadIdx.x)return;
    using namespace ugkp::diagnostics;
    auto& report=*v.report;const auto& controls=*v.controls;
    if(!finite(total->boundary)){
        fail(v.diagnostics,38527,EntityKind::None,-1,total->boundary);return;
    }
    if(report.requiresLinearSolve){
        if(!finite(linear->initialResidual)||!finite(linear->finalResidual)){
            fail(v.diagnostics,38527,EntityKind::None,-1,linear->finalResidual);return;
        }
        ++report.linearSolves;report.linearIterations+=linear->iterations;
        if(!linear->converged)recordWarning(v.diagnostics,makeRecord(Code::AccuracyResidual,
            38527,4,linear->iterations,EntityKind::None,-1,-1,linear->finalResidual,linear->targetResidual,0,Quantity::LinearSystem));
    }
    ++report.iterations;report.linearPrepared=false;
    report.massResidual=total->mass;report.energyResidual=total->energy;report.cellEnergyResidual=total->cellEnergy;
    report.boundaryEnergy=total->boundary;report.temperatureResidual=total->change/controls.changeGoal;
    report.converged=total->mass<=1&&total->energy<=1&&total->change<=controls.changeGoal;
    report.complete=report.converged||report.iterations>=controls.iterations;
    if(report.complete&&!report.converged){
        const auto residual=maxValue(report.massResidual,maxValue(report.energyResidual,report.temperatureResidual));
        recordWarning(v.diagnostics,makeRecord(Code::AccuracyResidual,38528,4,report.iterations,
            EntityKind::None,-1,-1,residual,1));
    }
}

__global__ void selectRecovery(const ImplicitWindowReport* report,const int* pending,
    const DeviceContext* diagnostics,cudaGraphConditionalHandle allowed){
    if(!threadIdx.x)cudaGraphSetConditional(allowed,report->linearPrepared
        &&(!report->requiresLinearSolve||!pending||!*pending)&&!hasFatal(diagnostics));
}

__global__ void continueLoop(ImplicitWindowReport* report,const int* pending,const DeviceContext* diagnostics,
    cudaGraphConditionalHandle loop){
    if(!threadIdx.x){
        report->capacity=report->requiresLinearSolve&&pending&&*pending;
        cudaGraphSetConditional(loop,!report->capacity&&!report->complete&&!hasFatal(diagnostics));
    }
}
}

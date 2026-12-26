namespace {
bool prepareWindowRecession(const HostState& base,const std::vector<ImplicitWindowRemoval>& removal,
    const PhysicsConfig& p,Real dt,HostState& next,CoupledMeshSweeps& swept,CpuMaterialReport& report,
    std::string& error,WindowRecession* coupled,SolidComponents& bodies){
    next.surfaceFront=dryGeometryAux(base);
    const auto& surface=base.surface;
    const auto count=surface.solidFace.size();
    if(!hasSurfaceRecession(p.meshMotion.policy)||count==0)return true;
    if(surface.area.size()!=count||surface.solidCell.size()!=count
        ||(!surface.ablating.empty()&&surface.ablating.size()!=count)
        ||removal.size()!=count||!validateMaterialSweepRemainder(base,error,p.diagnostics)){
        if(error.empty())error="invalid material recession face layout";
        return false;
    }
    std::vector<Real> targets(count);
    auto remainder=base.solidSweepRemainder;
    bool needsMotion=false,newTarget=false;
    bool balanceRecession=true;
    for(std::size_t f=0;f<count;++f){
        const bool mobile=surface.ablating.empty()||surface.ablating[f];
        const int c=surface.solidCell[f];
        if(c<0||std::size_t(c)>=base.solid.size()){error="material recession donor missing";return false;}
        if(!mobile){
            if(removal[f].removed){error="accepted surface reaction on a fixed material face";return false;}
            if(!remainder.empty())remainder[f]=0;
        }else targets[f]=removal[f].target;
        const Real previous=remainder.empty()?0:remainder[f];
        newTarget|=targets[f]!=0;
        needsMotion|=targets[f]+previous!=0;
        // A prescribed support retains its complete trajectory.
        if(balanceRecession&&mag(next.surfaceFront[f].baseVelocity)>0)balanceRecession=false;
        next.surfaceFront[f]=materialRecessionFront(next.surfaceFront[f],targets[f],surface.area[f],dt);
    }
    if(coupled)coupled->faceVolume.assign(count,0);
    // An isolated impact may leave opposite face errors with zero net volume.
    // Carry these until the next physical recession instead of moving a resting body.
    if(!needsMotion||(balanceRecession&&!newTarget)){
        if(newTarget){
            // Every new target cancels its own carry. Actual sweep is zero.
            remainder.clear();
            next.surfaceFront=dryGeometryAux(base);
            for(std::size_t f=0;f<count;++f)
                next.surfaceFront[f]=materialRecessionFront(next.surfaceFront[f],0,surface.area[f],dt);
        }
        next.solidSweepRemainder=std::move(remainder);
        return true;
    }
    HostState old;
    old.gasMesh=base.gasMesh;old.solidMesh=base.solidMesh;old.surface=base.surface;
    old.surfaceFront=dryGeometryAux(base);old.solidSweepRemainder=std::move(remainder);
    SweepConstraintReport motion;
    auto controls=materialSweepControls(p.numerics.meshMotion);
    if(coupled)controls.deviceSweepOutput=coupled->deviceOutput;
    std::vector<Real> savedCarry;
    if(balanceRecession){
        if(!bodies.update(base.solidMesh,error))return false;
        // When only some disconnected solids recede, mask dormant bodies for
        // the geometry solve alone. The inventory still owns the full carry.
        auto& carry=old.solidSweepRemainder;
        if(bodies.bodies>1&&!carry.empty()){
            std::vector<unsigned char> active(bodies.bodies,0);
            for(std::size_t f=0;f<count;++f)
                if(targets[f]!=0)active[bodies.component[surface.solidCell[f]]]=1;
            for(std::size_t f=0;f<count;++f){
                if(carry[f]==0||active[bodies.component[surface.solidCell[f]]])continue;
                if(savedCarry.empty())savedCarry=carry;
                carry[f]=0;
            }
        }
        controls.cellBody=&bodies.component;
        controls.materialFaces=int(count);
        controls.bodyVolume.resize(bodies.bodies);
        for(std::size_t f=0;f<count;++f){
            const auto previous=carry.empty()?0:carry[f];
            controls.bodyVolume[bodies.component[surface.solidCell[f]]]+=targets[f]+previous;
        }
    }
    if(!moveCoupledMeshesConstrained(old,next.surfaceFront,targets,base.solid.size(),dt,next.gasMesh,next.solidMesh,next.surface,
        motion,error,controls,p.tolerances,nullptr,&swept)){
        if(motion.status==SweepConstraintStatus::InvalidTrajectory||motion.status==SweepConstraintStatus::Nonconverged)
            error+="; the recession step of this coupling window cannot be resolved by the mesh, reduce thermalCoupling.solidContactCouplingInterval";
        return false;
    }
    report.sweepProjected=!motion.projectedTargets.empty();
    if(report.sweepProjected&&motion.projectedTargets.size()!=count){
        error="projected recession target count mismatch";return false;
    }
    if(!savedCarry.empty()){
        old.solidSweepRemainder.swap(savedCarry);
        // savedCarry now contains the masked input. A dormant body retains
        // its prior residual without counting it as a projection loss.
        if(report.sweepProjected)for(std::size_t f=0;f<count;++f)
            if(old.solidSweepRemainder[f]!=savedCarry[f])
                motion.projectedTargets[f]+=old.solidSweepRemainder[f]-savedCarry[f];
    }
    if(!updateMaterialSweepRemainder(old,targets,swept.solid,next.solidMesh,next.solidSweepRemainder,
        error,p.diagnostics,motion.projectedTargets))return false;
    if(coupled)coupled->moved=true;
    ++report.geometrySolves;
    report.geometryCorrection=!identicalPoints(base.gasMesh.points,next.gasMesh.points)
        ||!identicalPoints(base.solidMesh.points,next.solidMesh.points);
    const Real gcl=std::max(maximumGclResidual(base.solidMesh,next.solidMesh,swept.solid),
        maximumGclResidual(base.gasMesh,next.gasMesh,swept.gas));
    if(!finite(gcl)){error="nonfinite window geometric conservation residual";return false;}
    report.gclResidual=gcl;
    next.budget.gclResidual=std::max(next.budget.gclResidual,gcl);
    const auto publish=[&](auto projected){
        for(std::size_t f=0;f<count;++f){
            const auto displacement=swept.solid[surface.solidFace[f]];
            if constexpr(decltype(projected)::value){
                const Real previous=old.solidSweepRemainder.empty()?0:old.solidSweepRemainder[f];
                const Real excluded=(targets[f]+previous)-motion.projectedTargets[f];
                const Real mismatch=absValue(targets[f]-displacement);
                report.sweepProjectionPeak=maxValue(report.sweepProjectionPeak,absValue(excluded));
                report.sweepProjectionL1+=absValue(excluded);
                report.sweepProjectionSum+=excluded;
                report.sweepPhysicalErrorPeak=maxValue(report.sweepPhysicalErrorPeak,mismatch);
                report.sweepPhysicalErrorL1+=mismatch;
            }
            next.surfaceFront[f]=materialRecessionFront(old.surfaceFront[f],displacement,surface.area[f],dt);
            next.surfaceFront[f].area=next.surface.area[f];
            next.surfaceFront[f].normal=PhysicalVec3{PhysicalReal(next.surface.normal[f].x),
                PhysicalReal(next.surface.normal[f].y),PhysicalReal(next.surface.normal[f].z)};
            if(coupled)coupled->faceVolume[f]=displacement;
            report.recessionVolume+=displacement;
            report.netSweptVolume+=displacement;
        }
    };
    if(report.sweepProjected)publish(std::true_type{});
    else publish(std::false_type{});
    return true;
}

bool prepareImplicitThermalGraph(MaterialBackend& backend,Foam::fvMesh& mesh,const HostState& endpoint,
    const PhysicsConfig& physics,const std::vector<Real>& swept,Real dt,const CpuMaterialControls& controls,
    MaterialConductionWorkspace& workspace,ugkp::gpu::SparseConjugateGradient& sparse,std::string& error){
    if(!prepareConductionWorkspace(mesh,endpoint,physics,workspace,error))return false;
    if(workspace.implicitConfigured&&implicitWindowMeshConfigured(backend,endpoint.solidMesh,swept))return true;
    const auto& native=*workspace.mesh;
    const std::vector<Real> volumes(native.V().begin(),native.V().end());
    const auto numbering=ugkp::gpu::foamBoundaryNumbering(native);
    std::vector<int> conductionFaces(native.nFaces());
    for(Foam::label f=0;f<native.nFaces();++f)conductionFaces[f]=numbering.finiteVolumeFace(int(f));
    if(!configureImplicitWindowMesh(backend,endpoint.solidMesh,swept,volumes,conductionFaces,error))return false;
    auto& temperature=*workspace.temperature;auto& conductivity=*workspace.conductivity;
    if(!ugkp::gpu::residentMaterialStartupSupported(conductivity,temperature)){
        error="material thermal discretization cannot provide a resident diffusion operator";return false;
    }
    temperature.correctBoundaryConditions();
    auto faceK=ugkp::gpu::thermalHarmonicBoundaryValues(conductivity);
    const auto device=implicitWindowThermalFields(backend);
    auto& diffusion=workspace.diffusion;
    auto equation=ugkp::gpu::residentImplicitThermalEquation(diffusion,sparse,faceK(),temperature,
        *workspace.capacity,*workspace.source,dt,false,device.capacity,device.source,device.stream,
        device.conductivity,false,&conductivity,&faceK());
    Foam::dictionary solver;
    solver.add("maxIter",Foam::label(controls.linearMaxIterations));
    if(!equation.configureResidentLocalSolve(solver)){
        error="material thermal matrix cannot provide a resident local solve";return false;
    }
    equation.fluxValues(false,false);
    workspace.implicitConfigured=configureImplicitWindowConduction(backend,diffusion,sparse,error);
    return workspace.implicitConfigured;
}

template<class Operation>
bool implicitWindowHostDiagnostics(const HostState& base,const CouplingInterval& window,const PhysicsConfig& config,
    std::string& error,const Operation& operation){
    ugkp::diagnostics::DeviceContext context{};
    ugkp::diagnostics::reset(context,window.identity.sequence,reinterpret_cast<std::uintptr_t>(&config),
        base.acceptedSteps,window.end);
    auto physics=config;physics.diagnostics=&context;physics.tolerances.diagnostics=&context;
    const bool healthy=operation(physics);
    auto snapshot=ugkp::diagnostics::takeSnapshot(context,ugkp::diagnostics::sourceCatalogue());
    if(!healthy&&!snapshot.hasFatal){
        snapshot.hasFatal=true;
        snapshot.fatal=ugkp::diagnostics::makeRecord(ugkp::diagnostics::Code::InvalidPhysicalState,10053,4);
        snapshot.fatal.step=context.step;snapshot.fatal.simulationTime=context.simulationTime;
        snapshot.fatal.instanceId=context.instanceId;snapshot.fatal.operationSequence=context.operationSequence;
        snapshot.sources.push_back({10053,"applications/CHMT/materials/ImplicitMaterialWindow.inl",
            __func__,__LINE__,error});
    }
    ugkp::diagnostics::dispatch(snapshot,ugkp::diagnostics::makeFoamSink());
    return healthy;
}
}

bool CpuMaterialDriver::prepareImplicitParent(const HostState& base,const CouplingInterval& window,
    const CpuMaterialControls& controls,bool deferRadiation,MaterialBackend*& bound,bool& appendSolve,std::string& error){
    bound=nullptr;appendSolve=false;
    if(base.solid.empty())return true;
    if(!data_->mesh){error="missing coupled material FV mesh";return false;}
    return implicitWindowHostDiagnostics(base,window,data_->model.physics,error,[&](const PhysicsConfig& physics){
        if(!data_->gpu&&!data_->begin(base,physics,error))return false;
        auto& device=*data_->gpu;
        if(!beginImplicitMaterialExchange(device,base,window,controls,error))return false;
        // Thermal expansion is applied only after the accepted heat solve.
        const auto motion=physics.meshMotion.policy;
        if((motion==MeshMotionPolicy::Static||motion==MeshMotionPolicy::ThermalExpansion)&&!deferRadiation){
            if(!data_->conduction)data_->conduction=std::make_unique<ugkp::gpu::SparseConjugateGradient>();
            if(!prepareImplicitThermalGraph(device,*data_->mesh,base,physics,{},window.end-window.begin,
                controls,data_->conductionWorkspace,*data_->conduction,error))return false;
            appendSolve=true;
        }
        bound=&device;
        return true;
    });
}

bool CpuMaterialDriver::finishImplicitParent(const HostState& base,HostState next,const CouplingInterval& window,
    const CpuMaterialControls& controls,const IntervalRadiationDeviceView& radiation,bool inParent,
    HostState& output,CpuMaterialReport& report,std::string& error){
    report=CpuMaterialReport{};
    if(next.time!=window.end||!sameMeshConnectivity(base.solidMesh,next.solidMesh)
        ||!sameMeshConnectivity(base.gasMesh,next.gasMesh)){
        error="resident material window endpoint does not match the gas window";return false;
    }
    if(base.solid.empty()){output=std::move(next);return true;}
    auto& device=*data_->gpu;
    WindowRecession recession;
    std::vector<ImplicitWindowRemoval> removal;
    if(!implicitWindowHostDiagnostics(base,window,data_->model.physics,error,[&](const PhysicsConfig& physics){
        if(hasSurfaceRecession(physics.meshMotion.policy)
            &&!collectImplicitWindowRemoval(device,removal,error))return false;
        CoupledMeshSweeps swept;
        const Real dt=window.end-window.begin;
        report.failureOrigin=MaterialFailureOrigin::GeometryNumerical;
        if(!prepareWindowRecession(base,removal,physics,dt,next,swept,report,error,
            data_->expansion.recessionOutput(recession,base.solidMesh.points.size()),data_->recessionBodies))return false;
        report.gasCorrection.sweep=std::move(swept.gas);
        report.failureOrigin=MaterialFailureOrigin::ConductionNumerical;
        if(!inParent){
            if(!data_->conduction)data_->conduction=std::make_unique<ugkp::gpu::SparseConjugateGradient>();
            if(!prepareImplicitThermalGraph(device,*data_->mesh,next,physics,swept.solid,dt,controls,
                data_->conductionWorkspace,*data_->conduction,error)||!runImplicitMaterialSolve(device,radiation,error))return false;
        }
        return true;
    }))return false;
    ImplicitWindowReport receipt;
    if(!completeImplicitMaterialSolve(device,receipt,error))return false;
    next.checkpointCarry.clear();
    // Schedule the optional submodel before reading the accepted inventory.
    if(!data_->expansion.enqueue(base,recession,device,window.end-window.begin,next.solid,error))return false;
    if(data_->expansion.enabled()){
        report.failureOrigin=MaterialFailureOrigin::GeometryNumerical;
        if(!implicitWindowHostDiagnostics(base,window,data_->model.physics,error,[&](const PhysicsConfig& physics){
            return data_->expansion.publish(device,base,physics,window.end-window.begin,next,report,error,recession);
        }))return false;
    }
    report.strippedMass=receipt.strippedMass;
    next.budget.boundaryEnergy+=receipt.boundaryEnergy;
    if(data_->model.physics.meshMotion.hasMechanicalRemoval()){
        report.shear=receipt.shear;report.impact=receipt.impact;
        debitMechanicalOutflow(next.budget,data_->model.physics,report.shear);
        debitMechanicalOutflow(next.budget,data_->model.physics,report.impact);
    }
    report.materialSteps=1;report.implicitIterations=receipt.iterations;report.implicitConverged=receipt.converged;
    report.massResidual=receipt.massResidual;report.thermalResidual=receipt.energyResidual;
    report.cellEnergyResidual=receipt.cellEnergyResidual;report.temperatureResidual=receipt.temperatureResidual;
    report.exchangeFrames=receipt.frames;
    report.materialLinearSolves=receipt.linearSolves;report.materialLinearIterations=receipt.linearIterations;
    report.deviceCommit={window.end,window.identity.sequence,base.acceptedSteps+1,true};
    report.failureOrigin=MaterialFailureOrigin::None;
    output=std::move(next);error.clear();return true;
}

bool CpuMaterialDriver::commitImplicitInventory(const HostState& state,std::string& error){
    return state.solid.empty()||commitImplicitMaterialInventory(*data_->gpu,state.solid,error);
}

void CpuMaterialDriver::snapshotConstitutive(const HostState& state,std::vector<MaterialFields>& output,
    std::vector<MaterialInventoryCarry>* carry){
    std::string error;
    if(!data_->gpu&&!data_->begin(state,data_->model.physics,error))throw std::runtime_error(error);
    if(!chmt::snapshotConstitutive(*data_->gpu,state,output,carry,error))throw std::runtime_error(error);
}

void CpuMaterialDriver::snapshotMaterialInventoryCarry(std::vector<MaterialInventoryCarry>& output){
    std::string error;
    if(data_->gpu&&!chmt::snapshotMaterialInventoryCarry(*data_->gpu,output,error))throw std::runtime_error(error);
}

void CpuMaterialDriver::snapshotMechanics(const HostState& state,std::vector<MechanicalField>& fields){
    data_->expansion.snapshot(state,fields);
}

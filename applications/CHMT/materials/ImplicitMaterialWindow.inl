namespace {
struct WindowRecession {
    std::vector<Real> faceVolume;
    std::vector<Real> removedReferenceVolume;
};
bool prepareWindowRecession(const HostState& base,const std::vector<ImplicitWindowRemoval>& removal,
    const PhysicsConfig& p,Real dt,HostState& next,CoupledMeshSweeps& swept,CpuMaterialReport& report,
    std::string& error,WindowRecession* coupled,SolidMechanics* elastic){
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
    bool needsMotion=false;
    for(std::size_t f=0;f<count;++f){
        const bool mobile=surface.ablating.empty()||surface.ablating[f];
        const int c=surface.solidCell[f];
        if(c<0||std::size_t(c)>=base.solid.size()){error="material recession donor missing";return false;}
        PhysicalReal condensed[Nc]{};
        bool removed=false;
        for(int k=0;k<Nc;++k){
            condensed[k]=removal[f].mass[k];
            removed|=condensed[k]!=0;
        }
        if(!mobile){
            if(removed){error="accepted surface reaction on a fixed material face";return false;}
            if(!remainder.empty())remainder[f]=0;
        }else if(removed){
            Real reference=0;
            if(addMaterialRecessionTarget(condensed,base.solid[c],base.solidMesh.volumes[c],p,targets[f],&reference)
                !=MaterialRecessionError::None){error="cannot recover the material recession target";return false;}
            if(coupled){
                if(coupled->removedReferenceVolume.empty())coupled->removedReferenceVolume.resize(base.solid.size());
                coupled->removedReferenceVolume[c]+=reference;

            }
        }
        const Real previous=remainder.empty()?0:remainder[f];
        needsMotion|=targets[f]+previous!=0;
        next.surfaceFront[f]=materialRecessionFront(next.surfaceFront[f],targets[f],surface.area[f],dt);
    }
    if(coupled)coupled->faceVolume.assign(count,0);
    if(!needsMotion){
        next.solidSweepRemainder=std::move(remainder);
        return true;
    }
    HostState old;
    old.gasMesh=base.gasMesh;old.solidMesh=base.solidMesh;old.surface=base.surface;
    old.surfaceFront=dryGeometryAux(base);old.solidSweepRemainder=std::move(remainder);
    SweepConstraintReport motion;
    auto controls=materialSweepControls(p.numerics.meshMotion);
    if(elastic)controls.deviceSweepOutput=elastic->recessionEndpoint(base.solidMesh.points.size());
    if(!moveCoupledMeshesConstrained(old,next.surfaceFront,targets,base.solid.size(),dt,next.gasMesh,next.solidMesh,next.surface,
        motion,error,controls,p.tolerances,nullptr,&swept)){
        if(motion.status==SweepConstraintStatus::InvalidTrajectory||motion.status==SweepConstraintStatus::Nonconverged)
            error+="; the recession step of this coupling window cannot be resolved by the mesh, reduce thermalCoupling.solidContactCouplingInterval";
        return false;
    }
    if(!updateMaterialSweepRemainder(old,targets,swept.solid,next.solidMesh,next.solidSweepRemainder,error,p.diagnostics))return false;
    ++report.geometrySolves;
    report.geometryCorrection=!identicalPoints(base.gasMesh.points,next.gasMesh.points)
        ||!identicalPoints(base.solidMesh.points,next.solidMesh.points);
    const Real gcl=std::max(maximumGclResidual(base.solidMesh,next.solidMesh,swept.solid),
        maximumGclResidual(base.gasMesh,next.gasMesh,swept.gas));
    if(!finite(gcl)){error="nonfinite window geometric conservation residual";return false;}
    report.gclResidual=gcl;
    next.budget.gclResidual=std::max(next.budget.gclResidual,gcl);
    for(std::size_t f=0;f<count;++f){
        const auto displacement=swept.solid[surface.solidFace[f]];
        next.surfaceFront[f]=materialRecessionFront(old.surfaceFront[f],displacement,surface.area[f],dt);
        next.surfaceFront[f].area=next.surface.area[f];
        next.surfaceFront[f].normal=PhysicalVec3{PhysicalReal(next.surface.normal[f].x),
            PhysicalReal(next.surface.normal[f].y),PhysicalReal(next.surface.normal[f].z)};
        if(coupled)coupled->faceVolume[f]=displacement;
        report.recessionVolume+=displacement;
        report.netSweptVolume+=displacement;
    }
    return true;
}

bool applyThermalExpansion(const HostState& base,const PhysicsConfig& p,Real dt,
    ThermalExpansionConnectivity& topology,HostState& next,CpuMaterialReport& report,std::string& error,
    const WindowRecession& recession,SolidMechanics& mechanics)
{
    const bool coupled=hasSurfaceRecession(p.meshMotion.policy);
    const bool receded=coupled && report.geometrySolves!=0;
    const auto& carry=coupled?base.thermalSweepRemainder:base.solidSweepRemainder;
    auto& nextCarry=coupled?next.thermalSweepRemainder:next.solidSweepRemainder;
    std::vector<Real> targets;
    const bool elastic=p.meshMotion.elastic;
    std::vector<Vec3> endpoint,updatedReference;
    if(elastic){
        MechanicalReport solved;
        if(!mechanics.collect(endpoint,receded?&updatedReference:nullptr,solved,error))return false;
        report.mechanicalIterations=solved.iterations;report.mechanicalResidual=solved.relativeResidual;
        nextCarry.clear();
        if(!receded&&identicalPoints(endpoint,base.solidMesh.points))return true;
        targets.resize(base.surface.solidFace.size());
        next.surfaceFront=dryGeometryAux(base);
    }else{
        if(!thermalExpansionTargets(base,next.solid,p,topology,targets,error,recession.removedReferenceVolume,
            receded?&next.surface:nullptr))return false;
        if(!carry.empty()&&carry.size()!=targets.size()){error="thermal carry does not cover the material interface";return false;}
        bool move=false;
        for(std::size_t f=0;f<targets.size();++f)
            move|=targets[f]+(carry.empty()?0:carry[f])!=0;
        if(!move){nextCarry.clear();return true;}
    }

    // Dilation follows the retained material, on the interface produced by the
    // accepted recession. Only the first geometry transports condensed inventory.
    HostState recoiled;
    if(coupled&&!elastic){
        recoiled.gasMesh=std::move(next.gasMesh);recoiled.solidMesh=std::move(next.solidMesh);
        recoiled.surface=std::move(next.surface);recoiled.surfaceFront=next.surfaceFront;
        recoiled.solidSweepRemainder=carry;
    }
    const auto& geometry=coupled&&!elastic?recoiled:base;
    const auto& originalFront=coupled&&!elastic?recoiled.surfaceFront:next.surfaceFront;
    std::vector<SurfaceFront> front;
    front.reserve(targets.size());
    for(std::size_t f=0;f<targets.size();++f){
        front.push_back(materialRecessionFront(originalFront[f],targets[f],geometry.surface.area[f],dt));
        if(receded)front.back().baseVelocity={}; // the support already moved over this window
    }
    auto controls=materialSweepControls(p.numerics.meshMotion);
    controls.restrictMotionToAblatingFaces=false;
    if(elastic){
        controls.solidEndpoint=&endpoint;
        controls.deviceSolidEndpoint=mechanics.residentEndpoint();
    }
    CoupledMeshSweeps swept;SweepConstraintReport motion;
    if(!moveCoupledMeshesConstrained(geometry,front,targets,base.solid.size(),dt,next.gasMesh,next.solidMesh,next.surface,
        motion,error,controls,p.tolerances,nullptr,&swept,&originalFront))return false;

    // Publish one trajectory, with both old-point histories, mesh velocities and
    // face integrals measured from the original window, including on curved faces.
    if(elastic&&receded)next.solidMesh.referencePoints=std::move(updatedReference);
    if(receded&&!elastic){
        const auto gasPoints=std::move(next.gasMesh.points),solidPoints=std::move(next.solidMesh.points);
        if(!makeStageGeometry(base.gasMesh,gasPoints,dt,next.gasMesh,swept.gas,error,p.tolerances)
            ||!makeStageGeometry(base.solidMesh,solidPoints,dt,next.solidMesh,swept.solid,error,p.tolerances)
            ||!rebuildTrajectorySurface(base,next.gasMesh,next.solidMesh,dt,next.surface,error,p.tolerances))return false;
        next.surfaceFront=dryGeometryAux(base);
    }
    auto thermalSweeps=swept.solid;
    report.netSweptVolume=0;
    for(std::size_t f=0;f<targets.size();++f){
        const int face=base.surface.solidFace[f];const Real actual=swept.solid[face];
        if(receded){
            thermalSweeps[face]-=recession.faceVolume[f];
            next.surface.baseVelocity[f]=next.surfaceFront[f].baseVelocity;
        }
        next.surfaceFront[f]=materialRecessionFront(next.surfaceFront[f],actual,base.surface.area[f],dt);
        next.surfaceFront[f].area=next.surface.area[f];
        next.surfaceFront[f].normal=PhysicalVec3{PhysicalReal(next.surface.normal[f].x),
            PhysicalReal(next.surface.normal[f].y),PhysicalReal(next.surface.normal[f].z)};
        report.thermalExpansionVolume+=thermalSweeps[face];
        report.netSweptVolume+=actual;
    }
    if(!elastic&&!updateMaterialSweepRemainder(geometry,targets,thermalSweeps,next.solidMesh,nextCarry,error,p.diagnostics))return false;
    ++report.geometrySolves;
    report.geometryCorrection=!identicalPoints(base.gasMesh.points,next.gasMesh.points)
        ||!identicalPoints(base.solidMesh.points,next.solidMesh.points);
    report.gclResidual=std::max(maximumGclResidual(base.solidMesh,next.solidMesh,swept.solid),
        maximumGclResidual(base.gasMesh,next.gasMesh,swept.gas));
    if(!finite(report.gclResidual)){error="nonfinite thermal expansion geometric conservation residual";return false;}
    next.budget.gclResidual=std::max(next.budget.gclResidual,report.gclResidual);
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
            hasThermalExpansion(physics.meshMotion.policy)?&recession:nullptr,
            physics.meshMotion.elastic?&data_->mechanics:nullptr))return false;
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
    if(data_->model.physics.meshMotion.elastic){
        // Run directly on the accepted material stream before the legacy host inventory read.
        data_->mechanics.enqueue(base,report.geometrySolves!=0,data_->model,
            mechanicalInput(device),window.end-window.begin);
    }
    if(!collectImplicitInventory(device,next.solid,error))return false;
    if(hasThermalExpansion(data_->model.physics.meshMotion.policy)){
        report.failureOrigin=MaterialFailureOrigin::GeometryNumerical;
        if(!implicitWindowHostDiagnostics(base,window,data_->model.physics,error,[&](const PhysicsConfig& physics){
            return applyThermalExpansion(base,physics,window.end-window.begin,data_->expansionConnectivity,next,report,error,
                recession,data_->mechanics);
        }))return false;
    }
    next.budget.boundaryEnergy+=receipt.boundaryEnergy;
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

void CpuMaterialDriver::snapshotMechanics(const HostState& state,std::vector<MechanicalField>& fields){
    data_->mechanics.snapshot(state,data_->model,fields);
}

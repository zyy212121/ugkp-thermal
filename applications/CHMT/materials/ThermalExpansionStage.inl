// Included in the material driver's private namespace. The recession law
// supplies geometry and swept volumes without depending on an elasticity solver.
struct WindowRecession {
    bool moved=false;
    ugkp::gpu::geometry::Point* deviceOutput=nullptr;
    std::vector<Real> faceVolume;
};

class ThermalExpansionStage {
    const ModelConfig& model;
    SolidComponents topology;
    std::unique_ptr<SolidMechanics> mechanics;
public:
    explicit ThermalExpansionStage(const ModelConfig& m):model(m){
        if(enabled()&&m.physics.meshMotion.elastic)mechanics=std::make_unique<SolidMechanics>();
    }
    bool enabled()const{return hasThermalExpansion(model.physics.meshMotion.policy);}
    WindowRecession* recessionOutput(WindowRecession& result,std::size_t points){
        if(!enabled()||!hasSurfaceRecession(model.physics.meshMotion.policy))return nullptr;
        if(mechanics)result.deviceOutput=mechanics->recessionEndpoint(points);
        return &result;
    }
    bool enqueue(const HostState& base,const WindowRecession& recession,MaterialBackend& device,Real dt,
        std::vector<SolidQ>& inventory,std::string& error){
        if(!mechanics)return enabled()||collectImplicitInventory(device,inventory,error);
        mechanics->enqueue(base,recession.moved,model,mechanicalInput(device),dt,&inventory);
        return true;
    }
    bool publish(MaterialBackend&,const HostState&,const PhysicsConfig&,Real,HostState&,CpuMaterialReport&,
        std::string&,const WindowRecession&);
    void snapshot(const HostState& state,std::vector<MechanicalField>& fields){
        if(mechanics)mechanics->snapshot(state,model,fields);
    }
};

bool ThermalExpansionStage::publish(MaterialBackend& device,const HostState& base,const PhysicsConfig& p,Real dt,
    HostState& next,CpuMaterialReport& report,std::string& error,const WindowRecession& recession)
{
    const bool coupled=hasSurfaceRecession(p.meshMotion.policy);
    const bool receded=recession.moved;
    const auto& carry=coupled?base.thermalSweepRemainder:base.solidSweepRemainder;
    auto& nextCarry=coupled?next.thermalSweepRemainder:next.solidSweepRemainder;
    std::vector<Real> targets;
    const bool elastic=mechanics!=nullptr;
    std::vector<Vec3> endpoint,updatedReference;
    report.gasCorrection.normalWork.clear();
    if(elastic){
        MechanicalReport solved;
        if(!mechanics->collect(endpoint,receded?&updatedReference:nullptr,solved,error,&report.gasCorrection.normalWork))return false;
        report.mechanicalIterations=solved.iterations;report.mechanicalResidual=solved.relativeResidual;
        nextCarry.clear();
        if(!receded&&identicalPoints(endpoint,base.solidMesh.points))return true;
        targets.resize(base.surface.solidFace.size());
        next.surfaceFront=dryGeometryAux(base);
    }else{
        if(!topology.update(base.solidMesh,error)||!gpuFreeExpansion(device,topology.component,topology.bodies,
            topology.hash,receded?next.surface:base.surface,targets,next.solid,error))return false;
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
        controls.deviceSolidEndpoint=mechanics->residentEndpoint();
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
    // This trajectory already includes any recession. Replace the earlier sweep.
    report.gasCorrection.sweep=std::move(swept.gas);
    next.budget.gclResidual=std::max(next.budget.gclResidual,report.gclResidual);
    return true;
}

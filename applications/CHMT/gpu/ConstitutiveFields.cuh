// Included inside namespace chmt after MaterialBackend is defined.
namespace implicitWindowGpu {
__global__ void sampleMaterialFields(int n,const SolidQ* inventory,const Real* volume,
    const PhysicsConfig* physics,MaterialFields* output,DeviceContext* diagnostics){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=n)return;
    MaterialPrimitive w;
    if(!recoverMaterial(inventory[c],PhysicalReal(volume[c]),*physics,w)){
        fail(diagnostics,38530,EntityKind::Cell,c,volume[c]);return;
    }
    output[c]={Real(w.temperature)+w.temperatureLow,conversion(physics->constitutive,inventory[c]),
        w.permeability,w.conductivity,w.pressure};
}
}
bool snapshotConstitutive(MaterialBackend& b,const HostState& state,
    std::vector<MaterialFields>& output,std::vector<MaterialInventoryCarry>* carry,std::string& error){
    auto& s=b.implicit;
    if(b.current.size()!=state.solid.size()){error="material fields require the accepted inventory";return false;}
    const int n=state.solid.size(),threads=ugkp::gpu::workPlan().materialBlockThreads;
    if(!n)return true;
    // The accepted mesh may include mechanical dilation after the transport solve.
    if(!b.upload(s.fieldVolumes,state.solidMesh.volumes)||!b.allocate(s.materialFields,n))return b.failure(error);
    implicitWindowGpu::sampleMaterialFields<<<(n+threads-1)/threads,threads,0,b.stream.get()>>>(
        n,b.current.data(),s.fieldVolumes.data(),b.devicePhysics.data(),s.materialFields.data(),b.diagnostics.device());
    if(!b.fault.check(cudaGetLastError(),"sample material state")||!b.read(s.materialFields,output))return b.failure(error);
    if(carry&&s.committedCarry.data()&&!b.read(s.committedCarry,*carry))return b.failure(error);
    return b.finish(error);
}

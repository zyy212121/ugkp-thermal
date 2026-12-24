#include <cmath>
#pragma once
#include "gpu/SharedGasDeviceStorage.cuh"
#include "ParticleTrackingFace.H"
#include "../../../common/thermal/ParticleGasBinding.H"
#include "../../../common/thermal/ParticleGeometryApi.H"
#include "../../../common/thermal/ParticleStateApi.H"
#include "../../../common/thermal/ParticleSurfaceState.H"
#include "../../../common/thermal/ParticleInitialization.H"
#include "../../../common/thermal/GpuBackendApi.H"
namespace chmt {

class ParticleCouplingStorage {
    void* owner_=nullptr;
    CudaFault fault_;
    Buffer<int> boundaryKind_,faceOffsets_,facePoints_;
    Buffer<ugkp::thermal::ParticleGeometryPoint> currentPoints_,nextPoints_;
    bool movingSources_=false;
    bool uploadPoints(const std::vector<Vec3>& points,Buffer<ugkp::thermal::ParticleGeometryPoint>& storage,
        SharedGasDeviceStorage& gas,std::string& error){
        std::vector<ugkp::thermal::ParticleGeometryPoint> values;values.reserve(points.size());
        for(const auto& p:points)values.push_back({p.x,p.y,p.z});
        if(!storage.resize(values.size(),fault_)||!gas.write(storage.data(),values)){
            error=fault_.message.empty()?gas.error():fault_.message;return false;}
        return true;
    }
    Buffer<double> restitution_,tangential_;
    Buffer<double> impactMass_;
    Buffer<ugkp::thermal::ShearDetachmentStep> stripping_;
    ugkp::thermal::ParticleErosionLaw erosion_{};
    double shearTimeScale_=0;
    Buffer<GpuReal> surfaceTemperature_,surfaceUx_,surfaceUy_,surfaceUz_,surfaceEffusivity_;
    Buffer<GpuReal> movingCarrier_;
    ugkp::thermal::ParticleGasBinding gasBinding(const SharedGasDeviceStorage& gas)const{
        auto binding=ugkp::thermal::particleGasBinding(gas.hostView());
        if(movingCarrier_.size()){
            binding.flow.movingMesh=&gas.deviceView()->gasGeometry.enabled;
            binding.flow.movingCarrierNormal=movingCarrier_.data();
        }
        return binding;
    }
public:
    GpuReal* movingCarrier(){return movingCarrier_.data();}
    ParticleCouplingStorage()=default;
    ParticleCouplingStorage(const ParticleCouplingStorage&)=delete;
    ParticleCouplingStorage& operator=(const ParticleCouplingStorage&)=delete;
    ~ParticleCouplingStorage(){if(owner_)ugkwpGpuResidentStrictRelease(owner_);}
    void* owner()const{return owner_;}
    bool active()const{return owner_!=nullptr;}
    const GpuReal* gasFraction()const{return ugkp::thermal::particleGasVolumeFraction(owner_);}
    ugkp::thermal::ParticleWallExchangeView wallExchange()const{return ugkp::thermal::particleWallExchange(owner_);}
    ugkp::thermal::ParticleSurfaceState surface()const{return {surfaceTemperature_.data(),surfaceUx_.data(),surfaceUy_.data(),surfaceUz_.data(),surfaceEffusivity_.data(),
        erosion_,impactMass_.data(),stripping_.data(),shearTimeScale_};}
    bool result(int code,std::string& error)const {
        if(code){error=ugkwpGpuResidentStrictLastError();return false;}return true;
    }
    bool create(const ModelConfig& model,const HostState& state,SharedGasDeviceStorage& gas,
        cudaStream_t stream,std::string& error) {
        if(!model.physics.enableParticles)return true;
        auto config=model.particlePhase;
        config.packingIterations=model.particleNumerics.packingIterations;
        config.capacity=std::max(config.capacity,std::max(1,int(state.particles.size())));
        const int faces=state.gasMesh.owner.size();
        if(config.dragModel!=ugkp::exchange::none && model.physics.meshMotion.policy!=MeshMotionPolicy::Static
            && !movingCarrier_.resize(faces,fault_)){error=fault_.message;return false;}
        std::vector<unsigned char> contact(faces,0);
        for(int f:state.surface.gasFace)contact.at(f)=1;
        const auto& g=model.physics.gravity;const double gravity[3]={g.x,g.y,g.z};
        if(!gas.observeDiagnostics()){error=gas.error();return false;}
        if(!result(ugkp::thermal::createBoundParticlePhase(config,model.particleContact,
            gasBinding(gas),state.gasMesh.cellFaces.size(),
            contact.data(),gravity,&owner_),error))return false;
        if(!result(ugkp::thermal::setParticleNumericalControls(owner_,model.particleNumerics),error))return false;
        if(!boundaryKind_.resize(faces,fault_)||!restitution_.resize(faces,fault_)||!tangential_.resize(faces,fault_)
            ||!surfaceTemperature_.resize(faces,fault_)||!surfaceUx_.resize(faces,fault_)
            ||!surfaceUy_.resize(faces,fault_)||!surfaceUz_.resize(faces,fault_)||!surfaceEffusivity_.resize(faces,fault_)){
            error=fault_.message;return false;}

        const auto& motion=model.physics.meshMotion;
        erosion_=motion.particleErosion;
        shearTimeScale_=motion.shearDetachment.timeScale;
        if((erosion_.referenceYield>0&&!impactMass_.resize(faces,fault_))
            ||(shearTimeScale_>0&&!stripping_.resize(faces,fault_))){
            error=fault_.message;return false;
        }
        std::vector<int> kinds(faces,0);
        for(int f=0;f<faces;++f){const auto kind=state.gasMesh.boundaryKind[f];
            kinds[f]=contact[f]?ugkp::particleTracking::ThermalFaceKinds::contact:
                kind==BoundaryKind::Periodic?ugkp::particleTracking::ThermalFaceKinds::periodic:
                (kind==BoundaryKind::Slip||kind==BoundaryKind::Empty)?1:kind==BoundaryKind::NoSlip?2:
                (kind==BoundaryKind::Inlet||kind==BoundaryKind::Outlet)?ugkp::particleTracking::ThermalFaceKinds::escape:0;
        }
        const std::vector<double> unit(faces,1.);
        if(!gas.write(boundaryKind_.data(),kinds)||!gas.write(restitution_.data(),unit)||!gas.write(tangential_.data(),unit)){
            error=gas.error();return false;}
        if(!result(ugkp::thermal::bindParticleSurface(owner_,faces,surface()),error))return false;
        if(state.gasMesh.gasBoundary) {
            const auto& boundary=*state.gasMesh.gasBoundary;
            if(!result(ugkwpGpuResidentStrictConfigureBoundaryProgram(owner_,&boundary),error))return false;
        }
        const auto& inlet=model.particleInlet;
        if(!inlet.faces.empty()){
            std::vector<int> cells;std::vector<double> px,py,pz,u(inlet.faces.size(),0),
                temperature(inlet.faces.size(),inlet.temperature),theta(inlet.faces.size(),std::isfinite(inlet.theta)&&inlet.theta>0?inlet.theta:0);
            for(int f:inlet.faces){
                const int cell=state.gasMesh.owner.at(f);cells.push_back(cell);
                const auto a=state.gasMesh.faceCentres.at(f),c=state.gasMesh.cellCentres.at(cell);
                const auto x=ugkwp::injectionAnchor({a.x,a.y,a.z},{c.x,c.y,c.z});
                px.push_back(x.x);py.push_back(x.y);pz.push_back(x.z);
            }
            if(!result(ugkwpGpuResidentStrictUploadBoundarySources(owner_,inlet.faces.size(),cells.data(),inlet.faces.data(),
                px.data(),py.data(),pz.data(),u.data(),u.data(),u.data(),temperature.data(),theta.data(),u.data()),error)
                ||!result(ugkwpGpuResidentStrictConfigureParticleInjectionVelocity(owner_,inlet.velocitySpecified,
                    inlet.velocity[0],inlet.velocity[1],inlet.velocity[2]),error))return false;

            std::vector<int> offsets{0},vertices;
            for(int f:inlet.faces){
                for(int j=state.gasMesh.faceOffsets[f];j<state.gasMesh.faceOffsets[f+1];++j)
                    vertices.push_back(state.gasMesh.facePoints[j]);
                offsets.push_back(int(vertices.size()));
            }
            std::vector<ugkp::thermal::ParticleGeometryPoint> points;
            for(const auto& p:state.gasMesh.points)points.push_back({p.x,p.y,p.z});
            if(!result(ugkwpGpuResidentStrictUploadBoundarySourceGeometry(owner_,
                int(vertices.size()),offsets.data(),vertices.data(),
                int(points.size()),points.data()),error))return false;
        }
        if(config.dynamics.active() && !result(ugkwpGpuResidentStrictConfigureParticleGasDynamics(
            owner_,&config.dynamics,nullptr,nullptr),error))return false;
        if(!load(model,state,gas,stream,error))return false;
        movingSources_=!inlet.faces.empty()&&motion.policy!=MeshMotionPolicy::Static;
        return true;
    }
    bool refreshGeometry(const HostMesh& mesh,SharedGasDeviceStorage& gas,cudaStream_t stream,std::string& error){
        if(!owner_)return true;
        if(!result(ugkp::thermal::bindParticleGas(owner_,gasBinding(gas)),error))return false;
        gas.hostView().gasVolumeFraction=gasFraction();gas.hostView().particleWall=wallExchange();
        if(!gas.refreshView()){error=gas.error();return false;}
        if(movingSources_&&!uploadPoints(mesh.points,nextPoints_,gas,error))return false;
        return refreshTrackingGeometry(gas,stream,error);
    }

    bool refreshTrackingGeometry(const SharedGasDeviceStorage& gas,cudaStream_t stream,std::string& error,
        const ugkp::thermal::ParticleSurfaceGeometry* endpoint=nullptr){
        if(!owner_)return true;
        ugkp::thermal::ParticleTrackingBoundaryView view{
            gas.hostView().nFaces,boundaryKind_.data(),restitution_.data(),tangential_.data()};
        if(movingSources_){
            view.nPoints=endpoint?endpoint->nPoints:int(nextPoints_.size());
            view.points=endpoint?endpoint->points:nextPoints_.data();
            if(!view.points||!view.nPoints){error="particle injection requires moving mesh points";return false;}
        }
        return result(ugkp::thermal::refreshParticleTrackingGeometry(owner_,view,stream),error);
    }
    bool retainAcceptedGeometry(const HostMesh& mesh,SharedGasDeviceStorage& gas,cudaStream_t stream,std::string& error){
        if(!owner_)return true;
        return refreshGeometry(mesh,gas,stream,error)
            &&result(ugkp::thermal::refreshAcceptedParticleGeometryMoments(owner_,stream),error);
    }
    bool load(const ModelConfig& model,const HostState& state,SharedGasDeviceStorage& gas,
        cudaStream_t stream,std::string& error){
        if(!owner_)return true;
        if(!gas.observeDiagnostics()){error=gas.error();return false;}
        if(!refreshGeometry(state.gasMesh,gas,stream,error)||!gas.observeDiagnostics()){
            if(error.empty())error=gas.error();return false;}

        std::vector<ugkp::thermal::ParticleState<>> particles;particles.reserve(state.particles.size());
        for(const auto& value:state.particles){auto p=ugkp::thermal::adaptParticleState<ugkp::thermal::ParticleVector>(value);
            if(!ugkp::thermal::initializeMobileParticleHistory(p,model.particlePhase)){
                error="particle import requires a valid free-particle energy or complete attached thermal history";return false;}
            particles.push_back(p);
        }

        if(!result(ugkp::thermal::uploadParticleState(owner_,particles.size(),particles.data(),state.particleEddies),error))return false;
        if(!state.gasVoidFraction.empty()){
            const std::vector<double> wireFraction(state.gasVoidFraction.begin(),state.gasVoidFraction.end());
            if(!result(ugkwpGpuResidentStrictUploadEpsGPrev(owner_,wireFraction.data()),error))return false;
        }
        if(!model.particleInlet.faces.empty()){
            if(state.particleSourceFaces!=model.particleInlet.faces||state.particleSourceResidualMass.size()!=state.particleSourceFaces.size()){
                error="particle source residual layout mismatch";return false;
            }
            const std::vector<double> wireMass(state.particleSourceResidualMass.begin(),state.particleSourceResidualMass.end());
            if(!result(ugkwpGpuResidentStrictUploadSourceResidualMass(owner_,state.particleSourceFaces.size(),
                state.particleSourceFaces.data(),wireMass.data()),error))return false;
        }
        return true;
    }
    bool mapGeometry(const ugkp::thermal::ParticleSurfaceGeometry& previous,
        const ugkp::thermal::ParticleSurfaceGeometry& next,cudaStream_t stream,std::string& error){
        return !owner_||result(ugkp::thermal::mapAttachedParticles(owner_,previous,next,nullptr,stream),error);
    }
    bool mapGeometry(const HostMesh& previous,const HostMesh& next,SharedGasDeviceStorage& gas,
        cudaStream_t stream,std::string& error){
        if(!owner_)return true;
        if(previous.points.size()!=next.points.size()||previous.faceOffsets!=next.faceOffsets
            ||previous.facePoints!=next.facePoints||previous.owner!=next.owner||previous.neighbour!=next.neighbour){
            error="attached particle mapping requires topology-preserving mesh motion";return false;}
        if(!faceOffsets_.size()){
            if(!faceOffsets_.resize(previous.faceOffsets.size(),fault_)||!facePoints_.resize(previous.facePoints.size(),fault_)
                ||!gas.write(faceOffsets_.data(),previous.faceOffsets)||!gas.write(facePoints_.data(),previous.facePoints)){
                error=fault_.message.empty()?gas.error():fault_.message;return false;}
        }
        if(!uploadPoints(previous.points,currentPoints_,gas,error)
            ||!uploadPoints(next.points,nextPoints_,gas,error))return false;
        ugkp::thermal::ParticleSurfaceGeometry old{int(previous.owner.size()),int(previous.points.size()),
            faceOffsets_.data(),facePoints_.data(),gas.hostView().faceOwner,currentPoints_.data()};
        auto endpoint=old;endpoint.points=nextPoints_.data();
        return result(ugkp::thermal::mapAttachedParticles(owner_,old,endpoint,nullptr,stream),error);
    }
    static ParticleQ adaptSnapshot(const ugkp::thermal::ParticleState<>& p) { return ugkp::thermal::adaptParticleState<Vec3,PhysicalVec3>(p); }
    bool download(HostState& state,std::string& error){
        if(!owner_)return true;
        std::vector<ugkp::thermal::ParticleState<>> particles;
        if(!result(ugkp::thermal::downloadParticleState(owner_,particles,state.particleEddies),error))return false;
        int sources=0;
        if(!result(ugkwpGpuResidentStrictDownloadSourceResidualMass(owner_,&sources,0,nullptr,nullptr),error))return false;
        state.particleSourceFaces.resize(sources);state.particleSourceResidualMass.resize(sources);
        std::vector<double> wireMass(sources);
        if(sources&&!result(ugkwpGpuResidentStrictDownloadSourceResidualMass(owner_,&sources,sources,
            state.particleSourceFaces.data(),wireMass.data()),error))return false;
        state.particleSourceResidualMass.assign(wireMass.begin(),wireMass.end());
        state.particles.clear();state.particles.reserve(particles.size());
        for(const auto& p:particles)state.particles.push_back(adaptSnapshot(p));
        return true;
    }
};
}

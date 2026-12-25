#ifndef CHMT_MESH_GEOMETRY_GPU_H
#define CHMT_MESH_GEOMETRY_GPU_H
#include "mesh/Geometry.H"
#include "mesh/GeometryDiagnostics.H"
#include "gpu/PolyhedralGeometry.H"
#include "gpu/InterfaceGasStage.H"
#include "gpu/LocalFrameStageGeometry.H"
#include "mesh/EmptyExtrusion.H"
#include <algorithm>
#include <utility>
#include <set>
namespace chmt { namespace geometry_device {
namespace backend=ugkp::gpu::geometry;
template<class Points> std::vector<backend::Point> pack(const Points& input){
    std::vector<backend::Point> out;out.reserve(input.size());for(const auto& p:input)out.push_back({p.x,p.y,p.z});return out;
}
inline Vec3 unpack(backend::Point p){return {p.x,p.y,p.z};}
template<class Points> void unpack(const std::vector<backend::Point>& input,Points& output){
    output.resize(input.size());for(std::size_t p=0;p<input.size();++p)output[p]=unpack(input[p]);
}
inline backend::Topology faceTopology(const HostMesh& mesh){
    backend::Topology t;t.faceOffsets=mesh.faceOffsets;t.facePoints=mesh.facePoints;return t;
}
inline backend::PolyhedralGeometry& workspace(){thread_local backend::PolyhedralGeometry value;return value;}
inline bool failure(std::string& error,const char* text,int index){error=std::string(text)+" at index "+std::to_string(index);return false;}



struct MeshTopologyDefinition {
    backend::Topology topology;std::vector<unsigned char> manifold;std::vector<int> walls;
};
inline MeshTopologyDefinition meshTopology(const HostMesh& mesh){
    MeshTopologyDefinition definition;
    definition.topology=faceTopology(mesh);auto& t=definition.topology;t.cellOffsets=mesh.cellFaceOffsets;t.cellFaces=mesh.cellFaces;t.cellSigns=mesh.cellFaceSigns;t.vertexOffsets.push_back(0);
    const int count=mesh.cellFaceOffsets.size()-1;definition.manifold.assign(count,1);auto& manifold=definition.manifold;
    struct EdgeUse {
        std::pair<int,int> points;
        int orientation;
    };
    std::vector<EdgeUse> edges;
    std::vector<int> vertices;
    for (int c=0; c<count; ++c) {
        vertices.clear();
        edges.clear();
        for (int k=mesh.cellFaceOffsets[c]; k<mesh.cellFaceOffsets[c+1]; ++k) {
            const int f=mesh.cellFaces[k], sign=mesh.cellFaceSigns[k];
            const int begin=mesh.faceOffsets[f], end=mesh.faceOffsets[f+1];
            for (int j=begin; j<end; ++j) {
                const int a=mesh.facePoints[j], b=mesh.facePoints[j+1==end ? begin : j+1];
                vertices.push_back(a);
                edges.push_back({std::minmax(a,b), a<b ? sign : -sign});
            }
        }
        std::sort(vertices.begin(),vertices.end());
        t.vertices.insert(t.vertices.end(),vertices.begin(),std::unique(vertices.begin(),vertices.end()));
        t.vertexOffsets.push_back(t.vertices.size());

        std::sort(edges.begin(),edges.end(),[](const EdgeUse& a,const EdgeUse& b) {
            return a.points<b.points;
        });
        for (std::size_t first=0; first<edges.size();) {
            std::size_t end=first+1;
            while (end<edges.size() && edges[end].points==edges[first].points) ++end;
            if (end-first!=2 || edges[first].orientation!=-edges[first+1].orientation) {
                manifold[c]=0;
                break;
            }
            first=end;
        }
    }
    auto& walls=definition.walls;for(std::size_t f=0;f<mesh.boundaryKind.size();++f){const auto k=mesh.boundaryKind[f];
            if(k==BoundaryKind::NoSlip||k==BoundaryKind::Interface)walls.push_back(f);}
    return definition;
}


class RebuiltGeometry {
    backend::Topology topology_;std::vector<unsigned char> manifold_;backend::RebuildResult result_;
    bool hasWalls_=false;
public:
    explicit RebuiltGeometry(const HostMesh& mesh,bool wallDistances=true){
        auto definition=meshTopology(mesh);topology_=std::move(definition.topology);manifold_=std::move(definition.manifold);
        if(!wallDistances)definition.walls.clear();
        hasWalls_=!definition.walls.empty();
        result_=workspace().rebuild(topology_,pack(mesh.points),definition.walls);
    }
    bool faces(HostMesh& mesh,std::string& error)const{const auto& result=result_.faces;
    mesh.areaVectors.assign(result.size(),{});mesh.faceCentres.assign(result.size(),{});
    for(std::size_t f=0;f<result.size();++f){mesh.areaVectors[f]=unpack(result[f].area);
        if(result[f].invalid)return failure(error,"degenerate face area",f);mesh.faceCentres[f]=unpack(result[f].centre);}
    return true;
    }
    bool cells(HostMesh& mesh,std::string& error,ugkp::diagnostics::DeviceContext* diagnostics)const{
        const auto& result=result_.cells;const auto& t=topology_;const auto& manifold=manifold_;const int count=result.size();
    mesh.volumes.assign(count,0);mesh.cellCentres.assign(count,{});

    for(int c=0;c<count;++c){const auto& r=result[c];const Vec3 closure=unpack(r.closure);
        if(t.vertexOffsets[c+1]-t.vertexOffsets[c]<4)return failure(error,"degenerate cell geometry",c);
        if(!finite(closure)||!finite(r.areaSum))return failure(error,"nonfinite cell area closure",c);
        if(mag(closure)>1e-10*r.areaSum)geometryWarning(diagnostics,mag(closure),1e-10*r.areaSum,c,true,ugkp::diagnostics::EntityKind::Cell);
        if(!manifold[c])return failure(error,"nonclosed/nonmanifold cell edges",c);
        if(r.invalid==1)return failure(error,"inverted/nonpositive cell volume",c);
        mesh.volumes[c]=r.volume;mesh.cellCentres[c]=unpack(r.centre);
        if(r.invalid==2)return failure(error,"nonfinite cell centroid",c);}
    return true;
    }
    bool wallDistance(HostMesh& mesh,std::string& error)const{
        if(!hasWalls_)return true;
        const auto& result=result_.distance;
        if(result.size()!=mesh.wallDistance.size()){error="wall distance cell count mismatch";return false;}
    for(std::size_t c=0;c<result.size();++c){if(result[c].invalidFace>=0)return failure(error,"nonfinite wall triangle distance",result[c].invalidFace);
        if(!(result[c].distance>0)||!finite(result[c].distance))return failure(error,"invalid wall distance",c);mesh.wallDistance[c]=result[c].distance;}
    return true;
    }
};
inline void adjacency(const std::vector<std::set<int>>& rows,std::vector<int>& offsets,std::vector<int>& neighbours){
    offsets.assign(1,0);for(const auto& row:rows){neighbours.insert(neighbours.end(),row.begin(),row.end());offsets.push_back(neighbours.size());}
}


template<class Result> inline bool publishStageGeometry(const HostMesh& accepted,const Result& result,
    const std::vector<backend::Point>& points,HostMesh& output,std::vector<double>& sweep,std::string& error,ugkp::diagnostics::DeviceContext* diagnostics){
    if(diagnostics)for(unsigned int category=0;category<ugkp::diagnostics::warningCategoryCount;++category){
        const auto& source=result.diagnostics.warnings[category];if(!source.count)continue;
        auto& target=diagnostics->warnings[category];
        const auto before=target.count;
        if(!target.sampleClaim){ugkp::diagnostics::recordWarning(diagnostics,source.sample);target.count=before;}
        const std::uint64_t sum=std::uint64_t(before)+source.count;
        target.count=sum>0xffffffffu?0xffffffffu:static_cast<std::uint32_t>(sum);
        target.overflow|=source.overflow||(sum>0xffffffffu);
    }
    const auto status=result.status;using Failure=backend::StageGeometryFailure;
    if(status.failure!=Failure::None){
        const char* messages[]={"","invalid stage geometry tolerances","invalid stage interval","nonfinite vertex","degenerate face area","nonfinite cell area closure",
            "inverted/nonpositive cell volume","nonfinite cell centroid","rotational/nonmatching periodic areas unsupported","rotational/nontranslational periodic vertices unsupported",
            "duplicate tangential point in one layer","nonfinite wall triangle distance","invalid wall distance","nonzero normal trajectory displacement","layer-paired tangential trajectory differs",
            "zero-radius cell fan","nonfinite cell trajectory determinant","moving cell tetrahedral fan collapses or inverts","cell fan is not a single star-shaped volume",
            "cell inversion inside linear stage trajectory","nonfinite stage area/swept volume","nonfinite stage area closure"};
        if(status.failure==Failure::EmptyDuplicate||status.failure==Failure::EmptyNormal||status.failure==Failure::EmptyTangential)
            return empty_detail::reject(error,messages[int(status.failure)]);
        return failure(error,messages[int(status.failure)],status.index);
    }
    HostMesh candidate=accepted;unpack(points,candidate.points);
    candidate.oldPoints=accepted.points;candidate.oldVolumes=result.oldVolume;
    candidate.geometryVersion=accepted.geometryVersion+!identicalPoints(accepted.points,candidate.points);unpack(result.velocity,candidate.meshVelocity);
    const auto& geometry=result.endpoint;
    candidate.areaVectors.resize(geometry.faces.size());candidate.faceCentres.resize(geometry.faces.size());
    for(std::size_t f=0;f<geometry.faces.size();++f){candidate.areaVectors[f]=unpack(geometry.faces[f].area);candidate.faceCentres[f]=unpack(geometry.faces[f].centre);}
    candidate.volumes.resize(geometry.cells.size());candidate.cellCentres.resize(geometry.cells.size());candidate.wallDistance.resize(geometry.cells.size());
    for(std::size_t c=0;c<geometry.cells.size();++c){candidate.volumes[c]=geometry.cells[c].volume;candidate.cellCentres[c]=unpack(geometry.cells[c].centre);
        candidate.wallDistance[c]=geometry.distance[c].distance;}
    output=std::move(candidate);sweep=result.sweep;error.clear();return true;
}
inline bool publishInterfaceStage(const HostMesh& accepted,const backend::InterfaceGasStageResult& result,
    HostMesh& output,std::vector<double>& sweep,std::string& error,ugkp::diagnostics::DeviceContext* diagnostics){
    return publishStageGeometry(accepted,result,result.motion.points,output,sweep,error,diagnostics);
}
inline bool publishLocalFrameStage(const HostMesh& accepted,const backend::LocalFrameStageResult& result,
    HostMesh& output,std::vector<double>& sweep,std::string& error,ugkp::diagnostics::DeviceContext* diagnostics){
    return publishStageGeometry(accepted,result,result.points,output,sweep,error,diagnostics);
}

}}
#endif

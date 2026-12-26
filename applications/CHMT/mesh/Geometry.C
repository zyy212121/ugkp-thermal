#include "mesh/MeshConnectivity.H"
#include "mesh/Geometry.H"
#include "../../../common/gpu/LinearTrajectoryMath.H"
#include "../../../common/gpu/GeometryBoundaryMath.H"
#include "../../../common/gpu/StageGeometryMath.H"
#include "../../../common/gpu/SurfaceGeometryMath.H"
#include "../../../common/gpu/SurfaceSeamMath.H"
#include "mesh/GeometryGpu.H"
#include "../../../common/gpu/HarmonicSweepCorrection.H"
#include "../../../common/gpu/InterfaceGasPointMotion.H"
#include "../../../common/gpu/SweepResidual.H"
#include "mesh/GeometryDiagnostics.H"
#include "mesh/Motion.H"
#include "mesh/SweepConstraints.H"
#include "mesh/TrajectorySurface.H"
#include "mesh/EmptyExtrusion.H"
#include "mesh/SweepWorkspace.H"
#include <functional>
#include <algorithm>
#include <map>
#include <set>
#include <queue>
namespace chmt {
    namespace {
        bool errorAt(std::string& e, const char* what, int index) {
            e = std::string(what)+" at index "+std::to_string(index);
            return false;
        }
        Real meshScale(const std::vector<Vec3>& p) {
            if (p.empty())return 0;
            Vec3 lo = p[0], hi = p[0];
            for (auto x:p) {
                lo.x = std::min(lo.x, x.x);
                lo.y = std::min(lo.y, x.y);
                lo.z = std::min(lo.z, x.z);
                hi.x = std::max(hi.x, x.x);
                hi.y = std::max(hi.y, x.y);
                hi.z = std::max(hi.z, x.z);
            }
            return mag(hi-lo);
        }
        Vec3 triangleArea(Vec3 a, Vec3 b, Vec3 c) {
            return cross(b-a, c-a)*.5;
        }
        Real triangleDistance(Vec3 p, Vec3 a, Vec3 b, Vec3 c) {
            if(!finite(p)||!finite(a)||!finite(b)||!finite(c))return undefinedValue();
            using Point=std::array<long double,3>;
            const auto difference=[](Vec3 x,Vec3 y)->Point {
                return {{static_cast<long double>(x.x)-y.x,static_cast<long double>(x.y)-y.y,
                    static_cast<long double>(x.z)-y.z}};
            };
            const auto inner=[](const Point& x,const Point& y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];};
            const auto outer=[](const Point& x,const Point& y)->Point {
                return {{x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]}};
            };
            const Point ab=difference(b,a),ac=difference(c,a),ap=difference(p,a);
            const Point normal=outer(ab,ac);
            const long double areaSquared=inner(normal,normal);
            if(!std::isfinite(areaSquared))return undefinedValue();



            if(areaSquared>0) {
                const long double first=inner(outer(ab,ap),normal);
                const long double second=inner(outer(difference(c,b),difference(p,b)),normal);
                const long double third=inner(outer(difference(a,c),difference(p,c)),normal);
                if(!std::isfinite(first)||!std::isfinite(second)||!std::isfinite(third))return undefinedValue();
                if(first>=0 && second>=0 && third>=0)
                    return static_cast<Real>(std::abs(inner(ap,normal))/std::sqrt(areaSquared));
            }


            const auto segment=[&](Vec3 x,Vec3 y) {
                const Point edge=difference(y,x),offset=difference(p,x);
                const long double lengthSquared=inner(edge,edge);
                if(!std::isfinite(lengthSquared))return std::numeric_limits<long double>::quiet_NaN();
                const long double t=lengthSquared>0?std::max(0.L,std::min(1.L,inner(offset,edge)/lengthSquared)):0;
                Point separation{};
                for(int d=0;d<3;++d)separation[d]=offset[d]-t*edge[d];
                return std::sqrt(inner(separation,separation));
            };
            const long double abDistance=segment(a,b),bcDistance=segment(b,c),caDistance=segment(c,a);
            if(!std::isfinite(abDistance)||!std::isfinite(bcDistance)||!std::isfinite(caDistance))return undefinedValue();
            return static_cast<Real>(std::min(abDistance,std::min(bcDistance,caDistance)));
        }



        bool periodicGeometry(const HostMesh& m, std::string& error) {
            const int nf = static_cast<int>(m.owner.size());
            const Real scale = meshScale(m.points), tol = 1e-10*scale;
            for (int f = 0; f<nf; ++f)if (m.boundaryKind[f] == BoundaryKind::Periodic) {
                int p = m.periodicPartner[f];
                if (p<0 || p >= nf || p == f || m.periodicPartner[p] != f
                    || m.boundaryKind[p] != BoundaryKind::Periodic || m.neighbour[f] >= 0
                    || m.neighbour[p] >= 0)return errorAt(error, "invalid periodic pair", f);
                const int ownerVertices = m.faceOffsets[f+1]-m.faceOffsets[f];
                const int partnerVertices = m.faceOffsets[p+1]-m.faceOffsets[p];
                if (ownerVertices != partnerVertices) {
                    return errorAt(error, "nonconformal periodic face", f);
                }
                if (!ugkp::gpu::geometry::periodicAreaMatches(m.areaVectors[f],m.areaVectors[p]))return errorAt(error,
                    "rotational/nonmatching periodic areas unsupported", f);
                const Vec3 shift = m.faceCentres[p]-m.faceCentres[f];
                std::set<int> used;
                for (int i = m.faceOffsets[f]; i<m.faceOffsets[f+1]; ++i) {
                    const ugkp::gpu::geometry::TopologyView topology{m.faceOffsets.data(),m.facePoints.data(),nullptr,nullptr,nullptr,nullptr,nullptr};
                    const int found=ugkp::gpu::geometry::periodicVertexMatch(m.facePoints[i],p,topology,m.points.data(),shift,tol);
                    if (found<0 || !used.insert(found).second)return errorAt(error,
                        "rotational/nontranslational periodic vertices unsupported", f);
                }
            }
            return true;
        }
        bool geometryInPlace(HostMesh& m, std::string& error,empty_detail::Extrusion* extrusion=nullptr,bool* numericalFailure=nullptr,ugkp::diagnostics::DeviceContext* diagnostics=nullptr,bool wallDistances=true) {
            if(numericalFailure)*numericalFailure=true;
            if(extrusion)*extrusion=empty_detail::Extrusion{};
            const int nf = static_cast<int>(m.owner.size()), np = static_cast<int>(m.points.size());
            if (nf == 0 && np == 0) {
                m.volumes.clear();
                m.cellCentres.clear();
                m.areaVectors.clear();
                m.faceCentres.clear();
                m.cellFaceOffsets = {0};
                m.cellFaces.clear();
                m.cellFaceSigns.clear();
                return true;
            }

            if ((nf<1 || np<4 || m.neighbour.size() != m.owner.size()
                || m.boundaryKind.size() != m.owner.size() || m.faceOffsets.size() != m.owner.size()+1
                || m.faceOffsets.front() != 0
                || m.faceOffsets.back() != static_cast<int>(m.facePoints.size())))return errorAt(error,
                "incomplete polyhedral topology", -1);
            for (int f = 0; f<nf; ++f)if ((m.faceOffsets[f]<0 || m.faceOffsets[f+1]<m.faceOffsets[f]
                || m.faceOffsets[f+1]>static_cast<int>(m.facePoints.size())))return errorAt(error,
                "invalid face CSR offset", f);
            if (m.periodicPartner.empty())m.periodicPartner.assign(nf, -1);
            if ((m.periodicPartner.size() != m.owner.size()))return errorAt(error, "invalid periodic array", -1);
            if (m.faceIds.empty()) {
                m.faceIds.resize(nf);
                for (int f = 0; f<nf; ++f)m.faceIds[f] = f;
            }
            if ((m.faceIds.size() != m.owner.size()))return errorAt(error, "invalid persistent face IDs", -1);
            std::set<std::uint64_t> ids;
            for (auto id:m.faceIds)if ((!ids.insert(id).second))return errorAt(error,
                "duplicate persistent face ID", -1);
            for (int i = 0; i<np; ++i)if ((!finite(m.points[i])))return errorAt(error, "nonfinite vertex", i);
            int nc = 0;
            for (int f = 0; f<nf; ++f) {
                if ((m.owner[f]<0 || m.owner[f] >= nf || m.neighbour[f] >= nf || m.neighbour[f] == m.owner[f]
                    || m.neighbour[f]<-1))return errorAt(error, "invalid cell incidence", f);
                nc = std::max(nc, 1+std::max(m.owner[f], m.neighbour[f]));
                if (((m.neighbour[f] >= 0) != (m.boundaryKind[f] == BoundaryKind::Internal)))return errorAt(error,
                    "boundary/internal incidence mismatch", f);
                if ((m.faceOffsets[f+1]-m.faceOffsets[f]<3))return errorAt(error,
                    "face has fewer than three vertices", f);
                std::set<int> distinct;
                for (int k = m.faceOffsets[f]; k<m.faceOffsets[f+1]; ++k) {
                    int v = m.facePoints[k];
                    if ((v<0 || v >= np || !distinct.insert(v).second))return errorAt(error,
                        "invalid/duplicate face vertex", f);
                }
            }
            m.cellFaceOffsets.assign(nc+1, 0);
            for (int f = 0; f<nf; ++f) {
                ++m.cellFaceOffsets[m.owner[f]+1];
                if (m.neighbour[f] >= 0)++m.cellFaceOffsets[m.neighbour[f]+1];
            }
            for (int c = 0; c<nc; ++c)m.cellFaceOffsets[c+1] += m.cellFaceOffsets[c];
            m.cellFaces.resize(m.cellFaceOffsets.back());
            m.cellFaceSigns.resize(m.cellFaces.size());
            std::vector<int> cursor = m.cellFaceOffsets;
            for (int f = 0; f<nf; ++f) {
                int k = cursor[m.owner[f]]++;
                m.cellFaces[k] = f;
                m.cellFaceSigns[k] = 1;
                if (m.neighbour[f] >= 0) {
                    k = cursor[m.neighbour[f]]++;
                    m.cellFaces[k] = f;
                    m.cellFaceSigns[k] = -1;
                }
            }
            geometry_device::RebuiltGeometry deviceGeometry(m,wallDistances);
            if(!deviceGeometry.faces(m,error))return false;
            if(!deviceGeometry.cells(m,error,diagnostics))return false;
            if (!periodicGeometry(m, error))return false;
            m.wallDistance.assign(nc, 0);
            const bool hasEmpty=std::find(m.boundaryKind.begin(),m.boundaryKind.end(),BoundaryKind::Empty)
                !=m.boundaryKind.end();
            if(hasEmpty) {
                empty_detail::Extrusion representation;
                if(!(empty_detail::build(m,representation,error)))return false;
                if(extrusion)*extrusion=std::move(representation);
            }
            if(!deviceGeometry.wallDistance(m,error))return false;
            std::uint64_t h = 14695981039346656037ULL;
            auto mix = [&](std::uint64_t v) {
                for (int k = 0; k<8; ++k) {
                    h^=(v>>(8*k))&255;
                    h *= 1099511628211ULL;
                }
            };
            for (auto v:m.faceOffsets) {
                mix(v);
            }
            for (auto v:m.facePoints) {
                mix(v);
            }
            for (auto v:m.owner) {
                mix(v);
            }
            for (auto v:m.neighbour) {
                mix(v);
            }
            for (auto v:m.periodicPartner) {
                mix(v);
            }
            for (auto v:m.boundaryKind) {
                mix(static_cast<unsigned>(v));
            }
            m.topologyHash = h;
            error.clear();
            return true;
        }
        bool certifyLinearTrajectory(const HostMesh& mesh, const std::vector<Vec3>& endpoint, std::string& error,
            ugkp::diagnostics::DeviceContext* diagnostics=nullptr) {
            bool moving = false;
            for (std::size_t p=0;p<endpoint.size();++p)moving=moving || mag(endpoint[p]-mesh.points[p])>0;
            if(!moving)return true;



            std::vector<int> offsets(1,0),vertices;
            for(int cell=0;cell<static_cast<int>(mesh.volumes.size());++cell){
                std::set<int> unique;
                for(int k=mesh.cellFaceOffsets[cell];k<mesh.cellFaceOffsets[cell+1];++k){
                    const int face=mesh.cellFaces[k];
                    for(int j=mesh.faceOffsets[face];j<mesh.faceOffsets[face+1];++j)unique.insert(mesh.facePoints[j]);
                }
                vertices.insert(vertices.end(),unique.begin(),unique.end());offsets.push_back(vertices.size());
            }
            namespace geometry=ugkp::gpu::geometry;
            const geometry::TopologyView topology{mesh.faceOffsets.data(),mesh.facePoints.data(),mesh.cellFaceOffsets.data(),
                mesh.cellFaces.data(),mesh.cellFaceSigns.data(),offsets.data(),vertices.data()};
            for(int cell=0;cell<static_cast<int>(mesh.volumes.size());++cell){
                const auto warning=[&](Real value,Real limit,geometry::TrajectoryWarning){
                    geometryWarning(diagnostics,value,limit,cell,false,ugkp::diagnostics::EntityKind::Cell);
                };
                const auto result=geometry::certifyLinearCell<long double>(cell,topology,mesh.points.data(),endpoint.data(),warning);
                switch(result){
                    case geometry::TrajectoryFailure::None:break;
                    case geometry::TrajectoryFailure::ZeroRadius:return errorAt(error,"zero-radius cell fan",cell);
                    case geometry::TrajectoryFailure::NonfiniteDeterminant:return errorAt(error,"nonfinite cell trajectory determinant",cell);
                    case geometry::TrajectoryFailure::CollapsedFan:return errorAt(error,"moving cell tetrahedral fan collapses or inverts",cell);
                    case geometry::TrajectoryFailure::NonStarVolume:return errorAt(error,"cell fan is not a single star-shaped volume",cell);
                }
            }
            return true;
        }
        bool stageIntegrals(const HostMesh& m, const std::vector<Vec3>& endpoint, std::vector<Vec3>& area,
            std::vector<Real>& sweep, std::string& error,const empty_detail::Extrusion* representation=nullptr,bool* numericalFailure=nullptr) {
            if(numericalFailure)*numericalFailure=true;

            if ((endpoint.size() != m.points.size()))return errorAt(error,
                "topology-changing point count unsupported", -1);
            for (int p = 0; p < static_cast<int>(endpoint.size()); ++p) {
                if ((!finite(endpoint[p])))return errorAt(error, "nonfinite trajectory endpoint", p);
            }
            area.assign(m.owner.size(), {});
            sweep.assign(m.owner.size(), 0);
            bool emptyChecked=representation!=nullptr;
            if(representation && !empty_detail::trajectory(m,*representation,endpoint,error))return false;
            const auto deviceSweep=geometry_device::workspace().sweep(geometry_device::faceTopology(m),geometry_device::pack(m.points),geometry_device::pack(endpoint));
            for (int f = 0; f<static_cast<int>(m.owner.size()); ++f) {
                if(!emptyChecked && m.boundaryKind[f]==BoundaryKind::Empty) {
                    empty_detail::Extrusion extrusion;
                    if(!empty_detail::build(m,extrusion,error) || !empty_detail::trajectory(m,extrusion,endpoint,error))return false;
                    emptyChecked=true;
                }
                area[f]=geometry_device::unpack(deviceSweep[f].area);sweep[f]=deviceSweep[f].volume;
                if (!finite(area[f]) || !finite(sweep[f]))
                    return errorAt(error,"nonfinite stage area/swept volume",f);
            }
            return true;
        }
    }
    bool rebuildGeometryImpl(HostMesh& mesh, std::string& error,bool* numericalFailure,ugkp::diagnostics::DeviceContext* diagnostics=nullptr,bool wallDistances=true) {
        HostMesh candidate = mesh;
        if (!geometryInPlace(candidate, error,nullptr,numericalFailure,diagnostics,wallDistances))return false;
        mesh = std::move(candidate);
        return true;
    }
    bool makeStageAreaVectorsImpl(const HostMesh& accepted, const std::vector<Vec3>& endpoint,
        std::vector<Vec3>& output, std::string& error,bool* numericalFailure) {
        HostMesh old = accepted;
        empty_detail::Extrusion extrusion;
        if (!geometryInPlace(old, error,&extrusion,numericalFailure))return false;
        std::vector<Vec3> a;
        std::vector<Real>s;
        if (!stageIntegrals(old, endpoint, a, s, error,extrusion.axis>=0?&extrusion:nullptr,numericalFailure))return false;
        output = std::move(a);
        error.clear();
        return true;
    }
    Real maximumGclResidual(const HostMesh& oldMesh, const HostMesh& newMesh, const std::vector<Real>& sweep) {
        Real r = 0;
        if (sweep.size() != oldMesh.owner.size()
            || oldMesh.volumes.size() != newMesh.volumes.size())return std::numeric_limits<Real>::infinity();
        for (int c = 0; c<static_cast<int>(oldMesh.volumes.size()); ++c) {
            Real sum = 0;
            for (int k = oldMesh.cellFaceOffsets[c]; k < oldMesh.cellFaceOffsets[c+1]; ++k) {
                sum += oldMesh.cellFaceSigns[k]*sweep[oldMesh.cellFaces[k]];
            }
            r = std::max(r, absValue(newMesh.volumes[c]-oldMesh.volumes[c]-sum));
        }
        return r;
    }
    bool makeStageGeometryImpl(const HostMesh& accepted, const std::vector<Vec3>& endpoint, double interval,
        HostMesh& output, std::vector<double>& outputSweep, std::string& error, const Tolerances& tol,bool* numericalFailure,bool endpointWallDistances=true) {
        if(numericalFailure)*numericalFailure=true;

        if ((!finite(tol.absoluteGeometry) || tol.absoluteGeometry<0
            || !finite(tol.relativeGeometry) || tol.relativeGeometry<0))
            return errorAt(error, "invalid stage geometry tolerances", -1);
        if ((!finite(interval) || interval <= 0))return errorAt(error, "invalid stage interval", -1);
        if ((endpoint.size() != accepted.points.size()))return errorAt(error,
            "topology-changing point count unsupported", -1);
        HostMesh old = accepted;
        empty_detail::Extrusion extrusion;
        if (!geometryInPlace(old, error,&extrusion,numericalFailure,tol.diagnostics) || (!empty_detail::trajectory(old,extrusion,endpoint,error)))return false;
        const bool stationary=identicalPoints(old.points,endpoint);
        HostMesh candidate = old;
        candidate.points = endpoint;
        if (!stationary && !geometryInPlace(candidate, error,nullptr,numericalFailure,tol.diagnostics,endpointWallDistances))return false;
        if ((!sameMeshConnectivity(candidate,old)))return errorAt(error, "topology change unsupported", -1);
        {
        if (!stationary && !certifyLinearTrajectory(old, endpoint, error,tol.diagnostics))return false;

        HostMesh mid = old;
        for (std::size_t p = 0; p<endpoint.size(); ++p)mid.points[p] =
            ugkp::gpu::geometry::stageSample(old.points[p],endpoint[p],0,extrusion.axis);



        if ((!stationary || !identicalPoints(old.points,mid.points))
            && !geometryInPlace(mid, error,nullptr,numericalFailure,tol.diagnostics,false))return false;



        HostMesh oneThird = old, twoThird = old;
        for (std::size_t p = 0; p<endpoint.size(); ++p) {
            oneThird.points[p] = ugkp::gpu::geometry::stageSample(old.points[p],endpoint[p],1,extrusion.axis);
            twoThird.points[p] = ugkp::gpu::geometry::stageSample(old.points[p],endpoint[p],2,extrusion.axis);
        }
        if (((!stationary || !identicalPoints(old.points,oneThird.points))
                && !geometryInPlace(oneThird, error,nullptr,numericalFailure,tol.diagnostics,false))
            || ((!stationary || !identicalPoints(old.points,twoThird.points))
                && !geometryInPlace(twoThird, error,nullptr,numericalFailure,tol.diagnostics,false)))return false;
        for (int c = 0; c<static_cast<int>(old.volumes.size()); ++c) {
            if(ugkp::gpu::geometry::stageInteriorVolumeInverts(old.volumes[c],oneThird.volumes[c],twoThird.volumes[c],candidate.volumes[c]))
                return errorAt(error,"cell inversion inside linear stage trajectory",c);
        }
        }
        std::vector<Vec3> area;
        std::vector<Real>sweep;
        if (!stageIntegrals(old, endpoint, area, sweep, error,extrusion.axis>=0?&extrusion:nullptr,numericalFailure))return false;
        {
        for (int c = 0; c<static_cast<int>(old.volumes.size()); ++c) {
            const ugkp::gpu::geometry::TopologyView topology{old.faceOffsets.data(),old.facePoints.data(),old.cellFaceOffsets.data(),
                old.cellFaces.data(),old.cellFaceSigns.data(),nullptr,nullptr};
            const auto balance=ugkp::gpu::geometry::stageCellConservation(c,topology,old.volumes[c],candidate.volumes[c],
                [&](int f){return area[f];},[&](int f){return sweep[f];},tol.absoluteGeometry,tol.relativeGeometry);
            if(balance.invalid)return errorAt(error,"nonfinite stage area closure",c);
            if(balance.closure>balance.closureLimit)geometryWarning(tol.diagnostics,balance.closure,balance.closureLimit,c,true,ugkp::diagnostics::EntityKind::Cell);
            if(absValue(balance.residual)>balance.residualLimit)
                geometryWarning(tol.diagnostics,balance.residual,balance.residualLimit,c,true,ugkp::diagnostics::EntityKind::Cell);
        }
        for (int f = 0; f<static_cast<int>(old.owner.size()); ++f)if (old.boundaryKind[f] == BoundaryKind::Periodic) {
            int p = old.periodicPartner[f];
            Real limit = tol.absoluteGeometry+tol.relativeGeometry*std::max(absValue(sweep[f]),
                absValue(sweep[p]));
            if (absValue(sweep[f]+sweep[p])>limit) geometryWarning(tol.diagnostics,sweep[f]+sweep[p],limit,f);
        }
        }
        candidate.oldPoints = old.points;
        candidate.oldVolumes = old.volumes;
        candidate.geometryVersion = accepted.geometryVersion+!stationary;
        candidate.meshVelocity.resize(old.owner.size());
        for (std::size_t f = 0; f < old.owner.size(); ++f) {
            candidate.meshVelocity[f] = (candidate.faceCentres[f]-old.faceCentres[f])/interval;
        }
        output = std::move(candidate);
        outputSweep = std::move(sweep);
        error.clear();
        return true;
    }
    namespace {
    bool validatePrescribedPointMotion(const HostMesh& mesh,const std::vector<Vec3>& prescribedDisplacement,
        const std::vector<unsigned char>& prescribed,const std::vector<std::set<int>>& adjacency,bool hasEmpty,
        const empty_detail::Extrusion* knownExtrusion,std::string& error,const std::vector<ugkp::gpu::geometry::PointSlide>& slide){
        const int np=mesh.points.size();
        if(prescribed.size()!=mesh.points.size()||prescribedDisplacement.size()!=mesh.points.size())
            return errorAt(error,"point-motion array size",-1);
        if(hasEmpty) {
            empty_detail::Extrusion local;
            if(!knownExtrusion) {
                if(!empty_detail::build(mesh,local,error))return false;
                knownExtrusion=&local;
            }
            if(!empty_detail::prescribedMotion(*knownExtrusion,prescribedDisplacement,prescribed,error,slide))return false;
        }
        bool any = false;
        for (int p = 0; p<np; ++p) {
            if (prescribed[p]) {
                if ((!finite(prescribedDisplacement[p])))return errorAt(error, "nonfinite prescribed motion", p);
                any = true;
            }
            if ((adjacency[p].empty()))return errorAt(error, "isolated mesh point", p);
        }
        if ((np && !any))return errorAt(error, "harmonic motion lacks Dirichlet anchor", -1);
        return true;
    }
    bool prepareHarmonicTopology(const HostMesh& mesh,const std::vector<Vec3>& prescribedDisplacement,
        const std::vector<unsigned char>& prescribed,std::vector<int>& offsets,std::vector<int>& neighbours,
        std::string& error,const empty_detail::Extrusion* knownExtrusion,
        const std::vector<ugkp::gpu::geometry::PointSlide>& slide){
        const int np = static_cast<int>(mesh.points.size());
        if ((prescribed.size() != mesh.points.size()
            || prescribedDisplacement.size() != mesh.points.size()))return errorAt(error,
            "point-motion array size", -1);
        std::vector<std::set<int>> adjacency(np);
        bool hasEmpty=false;
        for (std::size_t f = 0; f<mesh.owner.size(); ++f) {
            hasEmpty=hasEmpty || (f<mesh.boundaryKind.size() && mesh.boundaryKind[f]==BoundaryKind::Empty);
            int begin = mesh.faceOffsets[f], end = mesh.faceOffsets[f+1];
            for (int k = begin; k<end; ++k) {
                int a = mesh.facePoints[k], b = mesh.facePoints[k+1 == end?begin:k+1];
                adjacency[a].insert(b);
                adjacency[b].insert(a);
            }
        }
        if(!validatePrescribedPointMotion(mesh,prescribedDisplacement,prescribed,adjacency,hasEmpty,knownExtrusion,error,slide))return false;
        geometry_device::adjacency(adjacency,offsets,neighbours);
        return true;
    }
    template<class Result>
    bool acceptHarmonic(const Result& result,Real tolerance,std::string& error,
        ugkp::diagnostics::DeviceContext* diagnostics){
        if(result.errorPoint>=0)return errorAt(error,result.errorKind==1?"zero-length motion edge":"nonfinite harmonic displacement",result.errorPoint);
        if(!(result.residual<=tolerance))geometryWarning(diagnostics,result.residual,tolerance,-1,false);
        error.clear();
        return true;
    }
    }
    bool harmonicPointMotion(const HostMesh& mesh, const std::vector<Vec3>& prescribedDisplacement,
        const std::vector<unsigned char>& prescribed, std::vector<Vec3>& output, std::string& error,
        ugkp::diagnostics::DeviceContext* diagnostics) {
        std::vector<int> offsets,neighbours;
        if(!prepareHarmonicTopology(mesh,prescribedDisplacement,prescribed,offsets,neighbours,error,nullptr,{}))return false;
        const SweepConstraintControls controls{};
        const Real tolerance=controls.harmonicRelativeTolerance*meshScale(mesh.points);
        geometry_device::backend::HarmonicPointMotion device(geometry_device::pack(mesh.points),offsets,neighbours,
            prescribed,tolerance,controls.harmonicMaximumIterations);
        const auto result=device.solve(geometry_device::pack(prescribedDisplacement));
        if(!acceptHarmonic(result,tolerance,error,diagnostics))return false;
        geometry_device::unpack(result.points,output);
        return true;
    }
    namespace {



        using DeviceGasStage = std::function<geometry_device::backend::InterfaceGasStage*(std::string&)>;
        using TrajectoryCheck = std::function<bool(const HostMesh&,const geometry_device::backend::LocalFrameStageView&,bool,std::string&,ugkp::diagnostics::DeviceContext*,bool&)>;
        bool constrainedMotionImpl(const HostMesh& input, const std::vector<int>& faces,
            const std::vector<Real>& targets, const std::vector<Vec3>& prescribedDisplacement,
            const std::vector<unsigned char>& prescribed, const std::vector<Vec3>& directions,
            Real interval, HostMesh& output, std::vector<Real>& actualSweeps,
            SweepConstraintReport& report, std::string& error, const SweepConstraintControls& controls,
            const TrajectoryCheck& extraCheck, const Tolerances& tolerances,
            bool* numericalFailure,const DeviceGasStage& gasStage,const std::vector<ugkp::gpu::geometry::PointSlide>& slide={}) {
            report=SweepConstraintReport{};
            if(numericalFailure)*numericalFailure=true;

            auto reject=[&](SweepConstraintStatus status,const std::string& message) {
                report.status=status; error=message; return false;
            };
            const std::size_t np=input.points.size();
            if ((faces.size()!=targets.size() || (!slide.empty()&&slide.size()!=np) || prescribedDisplacement.size()!=np
                || prescribed.size()!=np || directions.size()!=np || !(interval>0) || !finite(interval)
                || !finite(controls.absoluteVolumeTolerance) || controls.absoluteVolumeTolerance<0
                || !finite(controls.relativeVolumeTolerance) || controls.relativeVolumeTolerance<0
                || (!controls.faceVolumeTolerance.empty()&&controls.faceVolumeTolerance.size()!=faces.size())
                || !finite(controls.rankTolerance) || controls.rankTolerance<=0 || controls.rankTolerance>=1
                || controls.maximumIterations<1
                || !finite(tolerances.absoluteGeometry) || tolerances.absoluteGeometry<0
                || !finite(tolerances.relativeGeometry) || tolerances.relativeGeometry<0))
                return reject(SweepConstraintStatus::InvalidInput,"invalid swept-volume constraint inputs/controls");
            if((np>static_cast<std::size_t>(std::numeric_limits<int>::max())
                || input.owner.size()>static_cast<std::size_t>(std::numeric_limits<int>::max())
                || input.facePoints.size()>static_cast<std::size_t>(std::numeric_limits<int>::max())))
                return reject(SweepConstraintStatus::SizeLimit,"swept-volume mesh exceeds index representation");
            for (Real tolerance:controls.faceVolumeTolerance)if((!finite(tolerance)||tolerance<=0))
                return reject(SweepConstraintStatus::InvalidInput,"invalid per-face swept-volume error ceiling");
            HostMesh worldOld=input;
            if (!rebuildGeometryImpl(worldOld,error,numericalFailure,tolerances.diagnostics)) return false;




            Vec3 origin=worldOld.points.empty()?Vec3{}:worldOld.points.front();
            if(!controls.restrictMotionToAblatingFaces&&!faces.empty()&&faces.front()>=0
                &&std::size_t(faces.front())<worldOld.owner.size()){
                origin=worldOld.points[worldOld.facePoints[worldOld.faceOffsets[faces.front()]]];
            }
            HostMesh old=worldOld;
            Real coordinateMagnitude=0;
            for (auto& point:old.points) {
                coordinateMagnitude=maxValue(coordinateMagnitude,maxValue(absValue(point.x),
                    maxValue(absValue(point.y),absValue(point.z))));
                point-=origin;
            }
            if (!rebuildGeometryImpl(old,error,numericalFailure,tolerances.diagnostics)) return false;
            const Real coordinateUncertainty=std::numeric_limits<Real>::epsilon()*coordinateMagnitude;
            std::set<int> used;
            std::vector<Real> sweepScale;
            const Real length=meshScale(old.points);
            for (std::size_t i=0;i<faces.size();++i) {
                const int f=faces[i];
                if ((f<0 || f>=static_cast<int>(old.owner.size()) || old.neighbour[f]>=0
                    || !used.insert(f).second || !finite(targets[i])))
                    return reject(SweepConstraintStatus::InvalidInput,"invalid/duplicate boundary sweep constraint");
                sweepScale.push_back(mag(old.areaVectors[f])*length);
            }
            const auto sweepTarget=[&](std::size_t i){
                return i<report.projectedTargets.size()?report.projectedTargets[i]:targets[i];
            };
            const auto sweepTolerance=[&](std::size_t i,Real actual) {
                const Real requested=controls.absoluteVolumeTolerance
                    +controls.relativeVolumeTolerance*maxValue(absValue(sweepTarget(i)),absValue(actual));
                const Real geometricFloor=32*std::numeric_limits<Real>::epsilon()*sweepScale[i];
                const Real tolerance=maxValue(requested,geometricFloor);
                return controls.faceVolumeTolerance.empty()?tolerance:minValue(tolerance,controls.faceVolumeTolerance[i]);
            };
            std::vector<unsigned char> boundaryPoint(np,0);
            bool hasEmpty=false;
            for (std::size_t f=0;f<old.owner.size();++f) {
                hasEmpty=hasEmpty || old.boundaryKind[f]==BoundaryKind::Empty;
                if (old.neighbour[f]<0)
                    for (int k=old.faceOffsets[f];k<old.faceOffsets[f+1];++k) boundaryPoint[old.facePoints[k]]=1;
            }
            empty_detail::Extrusion extrusion;
            bool paired=true;
            if(hasEmpty) {
                paired=empty_detail::build(old,extrusion,error);

                if(!paired)return false;
                if(paired && !empty_detail::motionData(extrusion,prescribedDisplacement,prescribed,directions,error,slide))return false;
            }
            std::vector<int> movable;
            for (std::size_t p=0;p<np;++p) {
                if ((!finite(directions[p]) || !finite(prescribedDisplacement[p])))
                    return reject(SweepConstraintStatus::InvalidInput,"nonfinite constraint point data");
                if (mag(directions[p])>0) {
                    if ((!prescribed[p] || !boundaryPoint[p])) return reject(SweepConstraintStatus::InvalidInput,
                        "swept-volume correction DOF must be a prescribed boundary vertex");
                    movable.push_back(static_cast<int>(p));
                }
            }
            std::vector<int> metricMovable;
            if(hasEmpty && paired) {
                metricMovable=movable;movable.clear();
                for(int p:metricMovable)if(p<extrusion.mate[p])movable.push_back(p);
            }
            report.degreesOfFreedom=static_cast<int>(movable.size());
            std::vector<int> offsets,neighbours;
            if(!prepareHarmonicTopology(old,prescribedDisplacement,prescribed,offsets,neighbours,error,
                hasEmpty&&paired?&extrusion:nullptr,slide))return false;
            geometry_device::backend::SweepResidualDefinition residualDefinition;
            residualDefinition.topology=geometry_device::faceTopology(old);residualDefinition.old=geometry_device::pack(old.points);
            residualDefinition.faces=faces;residualDefinition.targets=targets;residualDefinition.scales=sweepScale;
            residualDefinition.faceCeiling=controls.faceVolumeTolerance;
            residualDefinition.absoluteTolerance=controls.absoluteVolumeTolerance;residualDefinition.relativeTolerance=controls.relativeVolumeTolerance;
            residualDefinition.rankTolerance=controls.rankTolerance;
            if(hasEmpty&&paired){residualDefinition.emptyAxis=extrusion.axis;residualDefinition.emptyMate=extrusion.mate;}
            geometry_device::backend::SweepResidualEvaluation deviceResidual(residualDefinition,coordinateUncertainty);
            const Real harmonicTolerance=controls.harmonicRelativeTolerance*length;
            geometry_device::backend::SweepResidualStatus initial;
            {
                geometry_device::backend::HarmonicPointMotion seed(residualDefinition.old,offsets,neighbours,
                    prescribed,harmonicTolerance,controls.harmonicMaximumIterations,slide);
                geometry_device::backend::HarmonicDeviceStatus motion;
                initial=deviceResidual.evaluateHarmonic(seed,geometry_device::pack(prescribedDisplacement),motion);
                if(!acceptHarmonic(motion,harmonicTolerance,error,tolerances.diagnostics))return false;
            }
            auto stageTopology=geometry_device::meshTopology(worldOld);
            geometry_device::backend::LocalFrameStageDefinition stageDefinition;
            stageDefinition.topology=std::move(stageTopology.topology);stageDefinition.walls=std::move(stageTopology.walls);
            stageDefinition.worldOld=geometry_device::pack(worldOld.points);stageDefinition.localOld=geometry_device::pack(old.points);
            stageDefinition.periodicPartner=worldOld.periodicPartner;
            if(hasEmpty){empty_detail::Extrusion worldExtrusion;if(!empty_detail::build(worldOld,worldExtrusion,error))return false;
                stageDefinition.emptyAxis=worldExtrusion.axis;stageDefinition.emptyMate=worldExtrusion.mate;}
            stageDefinition.deviceOutput=controls.deviceSweepOutput;
            geometry_device::backend::LocalFrameStageGeometry deviceStage(stageDefinition);
            bool residentCertified=false;
            const auto publishResidual=[&](const geometry_device::backend::SweepResidualStatus& result,Real& metric){
                if(numericalFailure)*numericalFailure=true;
                report.constraints=result.rows;metric=result.metric;
                report.maximumSweepResidual=result.maximumSweep;report.maximumPlanarityResidual=result.maximumPlanarity;
                using Failure=geometry_device::backend::SweepResidualFailure;
                switch(result.failure){
                    case Failure::None:return true;
                    case Failure::Endpoint:return errorAt(error,"nonfinite trajectory endpoint",result.index);
                    case Failure::EmptyNormal:return empty_detail::reject(error,"nonzero normal trajectory displacement");
                    case Failure::EmptyTangential:return empty_detail::reject(error,"layer-paired tangential trajectory differs");
                    case Failure::Sweep:return errorAt(error,"nonfinite stage area/swept volume",result.index);
                    case Failure::FaceResidual:return errorAt(error,"nonfinite swept-volume residual",result.index);
                    case Failure::PlanarResidual:return errorAt(error,"nonfinite planarity residual",result.index);
                    case Failure::Metric:return false;
                    case Failure::Layout:return errorAt(error,"invalid resident constraint layout",result.index);
                }
                return false;
            };
            auto certify=[&](HostMesh& certified,
                std::vector<Real>& measured,std::string& failure,bool enforceTargets,
                ugkp::diagnostics::DeviceContext* diagnostics,bool& recoverable) {
                recoverable=true;



                const auto stage=residentCertified?deviceStage.collect():deviceStage.solveBorrowed(deviceResidual.endpoint(),
                    {interval,tolerances.absoluteGeometry,tolerances.relativeGeometry});
                if(!geometry_device::publishLocalFrameStage(worldOld,stage,certified,measured,failure,diagnostics))return false;
                if(extraCheck&&!extraCheck(certified,deviceStage.view(),residentCertified,failure,diagnostics,recoverable))return false;
                if (enforceTargets) {
                    report.maximumSweepResidual=0;
                    for (std::size_t i=0;i<faces.size();++i) {
                        const Real actual=measured[faces[i]],residual=absValue(actual-sweepTarget(i));
                        report.maximumSweepResidual=maxValue(report.maximumSweepResidual,residual);
                        if(residual>sweepTolerance(i,actual)){
                            geometryWarning(tolerances.diagnostics,residual,sweepTolerance(i,actual),faces[i]);
                            if(!controls.restrictMotionToAblatingFaces)
                                return errorAt(failure,"thermal expansion published face sweep exceeds its tolerance",faces[i]);
                        }
                    }
                }
                return true;
            };
            Real metric=0;
            if (!publishResidual(initial,metric)) {
                return reject(SweepConstraintStatus::InvalidInput,"nonfinite swept-volume constraint residual");
            }

            if (metric<=1) {
                HostMesh certified; std::vector<Real> measured;
                bool recoverable=true;
                if (!certify(certified,measured,error,true,tolerances.diagnostics,recoverable)) {

                    report.status=SweepConstraintStatus::InvalidTrajectory; return false;
                }
                output=std::move(certified); actualSweeps=std::move(measured);
                report.status=SweepConstraintStatus::Success; error.clear(); return true;
            }
            try {



            using namespace sweep_detail;
            sweep_detail::Budget workspace(controls.maximumWorkspaceBytes,report.peakWorkspaceBytes);
            Reals pointWeight(np,0,Allocator<Real>(workspace));
            for (int f:faces) {
                const Real share=mag(old.areaVectors[f])/(old.faceOffsets[f+1]-old.faceOffsets[f]);
                for (int k=old.faceOffsets[f];k<old.faceOffsets[f+1];++k) pointWeight[old.facePoints[k]]+=share;
            }
            Real meanWeight=0; int weighted=0;
            for (int p:hasEmpty?metricMovable:movable) if (pointWeight[p]>0) { meanWeight+=pointWeight[p]; ++weighted; }
            meanWeight=weighted?meanWeight/weighted:1;


            report.streamedModes=true;
            geometry_device::backend::HarmonicSweepDefinition definition;
            definition.topology=std::move(residualDefinition.topology);definition.points=std::move(residualDefinition.old);
            definition.fixed=prescribed;definition.slide=slide;definition.faces=faces;definition.scales=sweepScale;
            definition.harmonicTolerance=harmonicTolerance;
            definition.harmonicMaximumIterations=controls.harmonicMaximumIterations;
            definition.offsets=std::move(offsets);
            definition.neighbours=std::move(neighbours);
            for(int p:movable){
                const Real weight=pointWeight[p]>0?pointWeight[p]:meanWeight;
                Real scale=length*::sqrt(meanWeight/weight);int partner=-1;
                if(hasEmpty){partner=extrusion.mate[p];const Real other=pointWeight[partner]>0?pointWeight[partner]:meanWeight;
                    scale=empty_detail::pairedScale(scale,length*::sqrt(meanWeight/other));}
                const Vec3 displacement=normalized(directions[p])*scale;
                definition.modes.push_back({p,partner,{displacement.x,displacement.y,displacement.z}});
            }
            if(!controls.recessionGroups.empty()&&!definition.modes.empty()){
                definition.recessionGroups=controls.recessionGroups;
                definition.adjustedTargets=deviceResidual.adjustableTargets();
                report.projectedTargets.resize(controls.materialFaces);
            }
            geometry_device::backend::HarmonicSweepCorrection deviceCorrection(definition,deviceResidual.planeCapacity());
            auto* gas=gasStage?gasStage(error):nullptr;
            if(gasStage&&!gas)return false;
            const auto solved=deviceResidual.refine(deviceCorrection,deviceStage,gas,
                {interval,tolerances.absoluteGeometry,tolerances.relativeGeometry},controls.rankTolerance,
                definition.harmonicTolerance,controls.maximumIterations,controls.maximumLineSearch,
                report.projectedTargets.empty()?nullptr:&report.projectedTargets);
            report.rank=solved.rank;report.iterations=solved.iterations;report.modeSolves+=solved.modeSolves;
            report.lineSearchTrials+=solved.lineSearchTrials;
            if(solved.modeWarnings)geometryWarning(tolerances.diagnostics,solved.modeResidual,definition.harmonicTolerance,-1,false);
            if(solved.rankWarnings)geometryRankWarning(tolerances.diagnostics,solved.rankResidual,solved.rankTolerance,solved.rankRow);
            if(solved.fatal.sourceSiteId){
                ugkp::diagnostics::recordFatal(tolerances.diagnostics,solved.fatal);
                return reject(SweepConstraintStatus::InvalidTrajectory,"resident trajectory certification failed");
            }
            if(solved.correctionError==1)return errorAt(error,"nonfinite correction boundary mode",solved.index);
            if(solved.correctionError==2)return errorAt(error,"harmonic point motion did not converge",-1);
            if(solved.correctionError)return reject(SweepConstraintStatus::Incompatible,"incompatible swept-volume/planarity constraints");
            if(!publishResidual(solved.retained,metric))
                return reject(SweepConstraintStatus::InvalidInput,"nonfinite retained swept-volume residual");
            residentCertified=solved.certificateCurrent;
            // With fixed ends the face equations can be dependent. Recover each
            // body's integral before re-certifying the retained ALE trajectory.
            if(metric>1&&!controls.bodyVolume.empty()){
                std::vector<int> pointBody;
                if(controls.bodyVolume.size()>1){
                    pointBody.assign(np,-1);
                    for(std::size_t f=0;f<old.owner.size();++f){
                        const auto body=controls.cellBody->at(old.owner[f]);
                        for(int k=old.faceOffsets[f];k<old.faceOffsets[f+1];++k){
                            int& b=pointBody[old.facePoints[k]];
                            if(b!=-1&&b!=body)return reject(SweepConstraintStatus::Incompatible,
                                "independent solids share a point at the recession boundary");
                            b=body;
                        }
                    }
                    for(int& b:pointBody)if(b<0)b=0;
                }
                if(!deviceResidual.balanceVolume(controls.materialFaces,controls.bodyVolume,pointBody))
                    return reject(SweepConstraintStatus::Incompatible,
                        "recession volume is incompatible with the movable boundary");
                residentCertified=false;
            }
            HostMesh certified;std::vector<Real> measured;bool recoverable=true;
            if(!certify(certified,measured,error,true,tolerances.diagnostics,recoverable)){
                report.status=SweepConstraintStatus::InvalidTrajectory;return false;
            }
            if(metric>1&&!controls.restrictMotionToAblatingFaces)
                return reject(SweepConstraintStatus::Nonconverged,"thermal expansion sweep/planarity constraints did not converge");
            if(metric>1)geometryWarning(tolerances.diagnostics,metric,1,-1,false);
            output=std::move(certified);actualSweeps=std::move(measured);
            report.status=SweepConstraintStatus::Success;error.clear();return true;
            } catch(const sweep_detail::WorkspaceLimit&) {

                throw;
            }
        }
        bool constrainedMotion(const HostMesh& input,const std::vector<int>& faces,
            const std::vector<Real>& targets,const std::vector<Vec3>& displacement,
            const std::vector<unsigned char>& fixed,const std::vector<Vec3>& directions,
            Real interval,HostMesh& output,std::vector<Real>& sweeps,SweepConstraintReport& report,
            std::string& error,const SweepConstraintControls& controls,
            const TrajectoryCheck& extraCheck,const Tolerances& tolerances,
            bool* numericalFailure=nullptr,const DeviceGasStage& gasStage={},const std::vector<ugkp::gpu::geometry::PointSlide>& slide={}) {
            try {
                return constrainedMotionImpl(input,faces,targets,displacement,fixed,directions,interval,
                    output,sweeps,report,error,controls,extraCheck,tolerances,numericalFailure,gasStage,slide);
            } catch(const sweep_detail::WorkspaceLimit&) {
                report.status=SweepConstraintStatus::SizeLimit;
                if(numericalFailure)*numericalFailure=false;
                error="swept-volume correction allocation size overflow";
            } catch(const std::bad_alloc&) {
                if(numericalFailure)*numericalFailure=false;
                report.status=SweepConstraintStatus::SizeLimit;
                error="swept-volume geometry allocation failed";
            } catch(const std::length_error&) {
                if(numericalFailure)*numericalFailure=false;
                report.status=SweepConstraintStatus::SizeLimit;
                error="swept-volume geometry allocation size overflow";
            }
            return false;
        }
    }
    bool constrainFaceSweeps(const HostMesh& old, const std::vector<int>& faces,
        const std::vector<Real>& targets, const std::vector<Vec3>& displacement,
        const std::vector<unsigned char>& fixed, const std::vector<Vec3>& directions,
        Real interval, HostMesh& output, std::vector<Real>& sweeps, SweepConstraintReport& report,
        std::string& error, const SweepConstraintControls& controls, const Tolerances& tolerances,bool* numericalFailure) {
        return constrainedMotion(old,faces,targets,displacement,fixed,directions,interval,
            output,sweeps,report,error,controls,TrajectoryCheck{},tolerances,numericalFailure);
    }

    namespace {
        void fixedPhysicalBoundaries(const HostMesh& mesh, std::vector<unsigned char>& fixed) {
            fixed.assign(mesh.points.size(), 0);
            for (std::size_t f = 0; f < mesh.owner.size(); ++f) {
                if (mesh.neighbour[f] >= 0)continue;
                for (int k = mesh.faceOffsets[f]; k < mesh.faceOffsets[f+1]; ++k) {
                    fixed[mesh.facePoints[k]] = 1;
                }
            }
        }
        // Release only ordinary gas wall normals over a local surface neighbourhood.
        // Its radius is the span of the touching interface facet, measured along
        // reference wall edges. It is independent of the wall angle and remains
        // unchanged when the current mesh slides. The harmonic energy interpolates
        // between the prescribed trace and the original sliding constraints.
        std::vector<Real> wallTransition(const HostMesh& mesh,const std::vector<int>& movingFaces,
            const std::vector<std::vector<int>>& incident,int emptyAxis) {
            const auto& x=mesh.referencePoints.size()==mesh.points.size()?mesh.referencePoints:mesh.points;
            // An Empty extrusion has no physical scale along its suppressed axis.
            const auto distance=[&](int a,int b){
                Vec3 edge=x[b]-x[a];
                if(emptyAxis>=0)(emptyAxis==0?edge.x:emptyAxis==1?edge.y:edge.z)=0;
                return mag(edge);
            };
            std::vector<Real> reach(x.size(),0);
            std::priority_queue<std::pair<Real,int>> queue;
            const auto offer=[&](int p,Real radius){
                if(radius>reach[p]){reach[p]=radius;queue.emplace(radius,p);}
            };
            const auto wall=[&](int f){return mesh.boundaryKind[f]==BoundaryKind::NoSlip;};
            for(int f:movingFaces){
                const int lo=mesh.faceOffsets[f],hi=mesh.faceOffsets[f+1];
                Real span=0;
                for(int k=lo;k<hi;++k){
                    const int a=mesh.facePoints[k],b=mesh.facePoints[k+1==hi?lo:k+1];
                    span=std::max(span,distance(a,b));
                }
                for(int k=lo;k<hi;++k){
                    const int p=mesh.facePoints[k];
                    if(std::any_of(incident[p].begin(),incident[p].end(),wall))offer(p,span);
                }
            }
            while(!queue.empty()){
                const auto [radius,p]=queue.top();queue.pop();
                if(radius<reach[p])continue;
                for(int f:incident[p])if(wall(f)){
                    const int lo=mesh.faceOffsets[f],hi=mesh.faceOffsets[f+1];
                    for(int k=lo;k<hi;++k)if(mesh.facePoints[k]==p){
                        for(int j:{k==lo?hi-1:k-1,k+1==hi?lo:k+1}){
                            const int q=mesh.facePoints[j];
                            offer(q,radius-distance(p,q));
                        }
                    }
                }
            }
            return reach;
        }
        bool slidingBoundaries(const HostMesh& mesh,const std::vector<int>& movingFaces,std::vector<unsigned char>& fixed,
            std::vector<ugkp::gpu::geometry::PointSlide>& slide,std::vector<int>& sideFaces,
            const empty_detail::Extrusion* extrusion,std::string& error,bool gasWalls=false) {
            const std::size_t np=mesh.points.size(),nf=mesh.owner.size();
            slide.assign(np,{});sideFaces.clear();
            if(mesh.boundaryPatch.size()!=nf||fixed.size()!=np)return errorAt(error,"boundary patch identity missing",-1);
            const int emptyAxis=extrusion?extrusion->axis:-1;
            if(emptyAxis>=0&&extrusion->mate.size()!=np)return errorAt(error,"Empty layer pairing missing",-1);
            const auto empty=[&](std::size_t f){return emptyAxis>=0&&mesh.boundaryKind[f]==BoundaryKind::Empty;};
            const auto slidable=[&](std::size_t f){const auto kind=mesh.boundaryKind[f];
                return mesh.neighbour[f]<0&&kind!=BoundaryKind::Interface&&kind!=BoundaryKind::Empty&&kind!=BoundaryKind::Periodic;};
            std::vector<unsigned char> touched(np,0),interfacePoint(np,0);
            for(int f:movingFaces)for(int k=mesh.faceOffsets[f];k<mesh.faceOffsets[f+1];++k)touched[mesh.facePoints[k]]=1;
            std::set<int> patches;
            for(std::size_t f=0;f<nf;++f){
                if(mesh.neighbour[f]>=0)continue;
                if(mesh.boundaryKind[f]==BoundaryKind::Interface){
                    for(int k=mesh.faceOffsets[f];k<mesh.faceOffsets[f+1];++k)interfacePoint[mesh.facePoints[k]]=1;
                    continue;
                }
                if(!slidable(f))continue;
                for(int k=mesh.faceOffsets[f];k<mesh.faceOffsets[f+1];++k)
                    if(touched[mesh.facePoints[k]]){patches.insert(mesh.boundaryPatch[f]);break;}
            }
            if(patches.empty()&&emptyAxis<0)return true;
            std::vector<std::vector<int>> incident(np);
            for(std::size_t f=0;f<nf;++f)if(mesh.neighbour[f]<0){
                for(int k=mesh.faceOffsets[f];k<mesh.faceOffsets[f+1];++k)incident[mesh.facePoints[k]].push_back(int(f));
                if(slidable(f)&&patches.count(mesh.boundaryPatch[f]))sideFaces.push_back(int(f));
            }
            const auto transition=gasWalls?wallTransition(mesh,movingFaces,incident,emptyAxis):std::vector<Real>{};
            for(std::size_t p=0;p<np;++p){
                if(interfacePoint[p]||incident[p].empty())continue;
                bool free=true;
                for(int f:incident[p])free=free&&(empty(f)||(slidable(f)&&patches.count(mesh.boundaryPatch[f])));
                if(!free)continue;
                std::vector<Vec3> basis;
                if(emptyAxis>=0){Vec3 e{};(emptyAxis==0?e.x:emptyAxis==1?e.y:e.z)=1;basis.push_back(e);}
                for(std::size_t i=0;i<incident[p].size();++i){
                    if(empty(incident[p][i]))continue;
                    if(gasWalls&&transition[p]>0&&mesh.boundaryKind[incident[p][i]]==BoundaryKind::NoSlip)continue;
                    const int patch=mesh.boundaryPatch[incident[p][i]];bool seen=false;
                    for(std::size_t j=0;j<i;++j)seen=seen||mesh.boundaryPatch[incident[p][j]]==patch;
                    if(seen)continue;
                    Vec3 q{};
                    for(std::size_t j=i;j<incident[p].size();++j)if(mesh.boundaryPatch[incident[p][j]]==patch)q+=mesh.areaVectors[incident[p][j]];
                    if(emptyAxis>=0)(emptyAxis==0?q.x:emptyAxis==1?q.y:q.z)=0;
                    q=normalized(q);
                    for(const auto& b:basis)q-=b*dot(q,b);
                    if(mag(q)>1e-10)basis.push_back(normalized(q));
                }
                if(basis.empty()){fixed[p]=0;continue;}
                if(basis.size()>=3)continue;
                const Vec3 axis=basis.size()==1?basis[0]:normalized(cross(basis[0],basis[1]));
                slide[p]={{axis.x,axis.y,axis.z},int(basis.size())};fixed[p]=0;
            }
            if(emptyAxis>=0)for(std::size_t p=0;p<np;++p){
                const int q=extrusion->mate[p];
                if(q<0||fixed[p]!=fixed[q])return errorAt(error,"Empty layer pair has inconsistent motion constraints",int(p));
                if(int(p)<q){slide[q]=slide[p];slide[p].mate=q;slide[q].mate=int(p);}
            }
            return true;
        }
        using SurfaceEdge=ugkp::gpu::geometry::SurfaceTopologyEdge;
        bool surfaceEdgeTopology(const HostMesh& solid, const SurfaceMesh& surface, std::vector<SurfaceEdge>& edges,
            std::vector<ugkp::gpu::geometry::SurfaceSeamPatch>& patches,std::string& error) {
            std::map<std::pair<int, int>, int> map;
            for (int i = 0; i<static_cast<int>(surface.solidFace.size()); ++i) {
                int f = surface.solidFace[i], begin = solid.faceOffsets[f], end = solid.faceOffsets[f+1];
                for (int k = begin; k<end; ++k) {
                    int a = solid.facePoints[k], b = solid.facePoints[k+1 == end?begin:k+1];
                    auto key = std::minmax(a, b);
                    auto hit = map.find(key);
                    if (hit == map.end()) {
                        map[key] = static_cast<int>(edges.size());
                        edges.push_back({a, b, i, -1});
                    } else {
                        auto& edge = edges[hit->second];
                        if ((edge.neighbour >= 0 || edge.a != b || edge.b != a))return errorAt(error,
                            "nonmanifold/inconsistently oriented surface edge", i);
                        edge.neighbour = i;
                        edge.neighbourA = a;
                        edge.neighbourB = b;
                    }
                }
            }
            patches.assign(edges.size(),{});
            for(std::size_t i=0;i<edges.size();++i){const auto edge=edges[i];
                if(edge.neighbour>=0)continue;
                for(int f=0;f<static_cast<int>(solid.owner.size());++f){
                    if(solid.boundaryKind[f]!=BoundaryKind::Periodic)continue;
                    bool hasA=false,hasB=false;
                    for(int k=solid.faceOffsets[f];k<solid.faceOffsets[f+1];++k){
                        hasA=hasA||solid.facePoints[k]==edge.a;hasB=hasB||solid.facePoints[k]==edge.b;}
                    if(hasA&&hasB){patches[i]={f,solid.periodicPartner[f]};break;}
                }
            }
            return true;
        }
        bool surfaceEdges(const HostMesh& solid,const SurfaceMesh& surface,std::vector<SurfaceEdge>& edges,
            std::string& error,bool* numericalFailure=nullptr){
            std::vector<ugkp::gpu::geometry::SurfaceSeamPatch> patches;
            if(!surfaceEdgeTopology(solid,surface,edges,patches,error))return false;


            std::vector<unsigned char> removed(edges.size(), 0);
            const Real tol = 1e-10*meshScale(solid.points);
            for (std::size_t i = 0; i<edges.size(); ++i) {
                auto& edge = edges[i];
                if (removed[i] || edge.neighbour >= 0)continue;
                const int patch=patches[i].face;
                if (patch<0)continue;
                Vec3 translation = solid.faceCentres[solid.periodicPartner[patch]]-solid.faceCentres[patch];
                const auto found=ugkp::gpu::geometry::matchSurfaceSeam(int(i),int(edges.size()),
                    edges.data(),removed.data(),solid.points.data(),translation,tol);
                if(found.ambiguous)return errorAt(error,"ambiguous periodic surface edge",static_cast<int>(i));
                const int match=found.edge;
                if (match<0){if(numericalFailure)*numericalFailure=false;
                    return errorAt(error, "unpaired periodic surface edge", static_cast<int>(i));}
                edge.neighbour = edges[match].owner;
                edge.neighbourA = edges[match].a;
                edge.neighbourB = edges[match].b;
                removed[match] = 1;
            }
            std::vector<SurfaceEdge> kept;
            for (std::size_t i = 0; i<edges.size(); ++i)if (!removed[i])kept.push_back(edges[i]);
            edges = std::move(kept);
            return true;
        }
        Vec3 trajectoryPoint(const HostMesh& mesh,const std::vector<Vec3>& endpoint,int p,Real t,bool empty) {
            return empty?mesh.points[p]+(endpoint[p]-mesh.points[p])*t:mesh.points[p]*(1-t)+endpoint[p]*t;
        }
        Vec3 faceAreaAt(const HostMesh& mesh, int f, const std::vector<Vec3>& endpoint, Real t,bool empty) {
            Vec3 result{};
            int begin = mesh.faceOffsets[f], end = mesh.faceOffsets[f+1];
            auto point = [&](int k) {
                int p = mesh.facePoints[k];
                return trajectoryPoint(mesh,endpoint,p,t,empty);
            };
            Vec3 a = point(begin);
            for (int k = begin+1; k+1<end; ++k)result += triangleArea(a, point(k), point(k+1));
            return result;
        }
        Real edgeSweepIntegrand(const HostMesh& mesh, const std::vector<Vec3>& endpoint,
            const SurfaceMesh& surface, const SurfaceEdge& edge, Real t,bool empty) {
            Vec3 a = trajectoryPoint(mesh,endpoint,edge.a,t,empty),
                b = trajectoryPoint(mesh,endpoint,edge.b,t,empty);
            Vec3 normal = normalized(faceAreaAt(mesh, surface.solidFace[edge.owner], endpoint, t,empty));
            if ((mag(normal) == 0))return undefinedValue();
            if (edge.neighbour >= 0) {
                Vec3 other = normalized(faceAreaAt(mesh, surface.solidFace[edge.neighbour], endpoint, t,empty));
                if ((mag(other) == 0))return undefinedValue();
                normal = normalized(normal+other);
            }
            if ((mag(normal) <= 1e-12 || mag(b-a) <= 0))return undefinedValue();
            Vec3 displacement = (endpoint[edge.a]-mesh.points[edge.a]+endpoint[edge.b]-mesh.points[edge.b])*.5;
            return dot(displacement, cross(b-a, normal));
        }
        Real edgeSweepQuadrature(const HostMesh& mesh, const std::vector<Vec3>& endpoint,
            const SurfaceMesh& surface, const SurfaceEdge& edge, int segments,bool empty) {



            constexpr Real x = .774596669241483377;
            Real sum = 0;
            for (int segment = 0; segment<segments; ++segment) {
                Real a = Real(segment)/segments, b = Real(segment+1)/segments, c = .5*(a+b), h = .5*(b-a);
                sum += h*((5.0/9)*edgeSweepIntegrand(mesh, endpoint, surface, edge,
                    c-h*x,empty)+(8.0/9)*edgeSweepIntegrand(mesh, endpoint, surface, edge,
                    c,empty)+(5.0/9)*edgeSweepIntegrand(mesh, endpoint, surface, edge, c+h*x,empty));
            }
            return sum;
        }
    }
    bool buildSurfaceSeamTopology(const HostMesh& mesh,const SurfaceMesh& surface,
        std::vector<ugkp::gpu::geometry::SurfaceTopologyEdge>& edges,
        std::vector<ugkp::gpu::geometry::SurfaceSeamPatch>& patches,std::string& error){
        std::vector<ugkp::gpu::geometry::SurfaceTopologyEdge> nextEdges;
        std::vector<ugkp::gpu::geometry::SurfaceSeamPatch> nextPatches;
        if(!surfaceEdgeTopology(mesh,surface,nextEdges,nextPatches,error))return false;
        edges=std::move(nextEdges);patches=std::move(nextPatches);error.clear();return true;
    }
    bool integrateSurfaceEdgeSweep(const HostMesh& mesh, const std::vector<Vec3>& endpoint, int faceOwner,
        int faceNeighbour, int pointA, int pointB, int segments, Real& output, std::string& error) {
        if (endpoint.size() != mesh.points.size() || faceOwner<0
            || faceOwner >= static_cast<int>(mesh.owner.size()) || faceNeighbour<-1
            || faceNeighbour >= static_cast<int>(mesh.owner.size()) || pointA<0 || pointB<0
            || pointA >= static_cast<int>(mesh.points.size())
            || pointB >= static_cast<int>(mesh.points.size()) || pointA == pointB
            || segments<1)return errorAt(error, "invalid surface edge quadrature input", faceOwner);
        empty_detail::Extrusion extrusion;
        for(auto kind:mesh.boundaryKind)if(kind==BoundaryKind::Empty) {
            if(!empty_detail::build(mesh,extrusion,error) || !empty_detail::trajectory(mesh,extrusion,endpoint,error))return false;
            break;
        }
        const auto result=geometry_device::workspace().surfaceEdges(geometry_device::faceTopology(mesh),
            geometry_device::pack(mesh.points),geometry_device::pack(endpoint),
            {{pointA,pointB,faceOwner,faceNeighbour,-1,-1}},extrusion.axis>=0,segments);
        const Real value=result.front().sweep;
        if (!finite(value))return errorAt(error, "degenerate moving surface hinge/edge", faceOwner);
        output = value;
        error.clear();
        return true;
    }
    bool surfaceAreaMetricChange(const SurfaceMesh& s, std::vector<Real>& output, std::string& error) {
        if (s.oldArea.size() != s.area.size() || s.edgeOwner.size() != s.edgeNeighbour.size()
            || s.edgeOwner.size() != s.sweptEdgeArea.size())return errorAt(error,
            "incomplete surface metric arrays", -1);
        std::vector<Real> result(s.area.size());
        for (std::size_t f = 0; f<s.area.size(); ++f) {
            if (!finite(s.area[f]) || !finite(s.oldArea[f]) || s.area[f] <= 0
                || s.oldArea[f] <= 0)return errorAt(error, "invalid surface area", static_cast<int>(f));
            result[f] = s.area[f]-s.oldArea[f];
        }
        for (std::size_t e = 0; e<s.edgeOwner.size(); ++e) {
            int o = s.edgeOwner[e], n = s.edgeNeighbour[e];
            if (o<0 || o >= static_cast<int>(result.size()) || n<-1 || n >= static_cast<int>(result.size())
                || !finite(s.sweptEdgeArea[e]))return errorAt(error, "invalid surface metric edge",
                static_cast<int>(e));
            result[o] -= s.sweptEdgeArea[e];
            if (n >= 0)result[n] += s.sweptEdgeArea[e];
        }
        output = std::move(result);
        error.clear();
        return true;
    }
    bool mapConformalInterfaceImpl(const HostMesh& gas, const HostMesh& solid,
        const std::vector<int>& solidFaces,
        const std::vector<int>& gasCandidates, std::vector<int>& mappedGasFaces,
        std::vector<int>& solidToGas, std::string& error,bool* numericalFailure=nullptr) {
            if(numericalFailure)*numericalFailure=true;
        const std::size_t count=solidFaces.size();

        auto topologyValid=[](const HostMesh& mesh) {
            if (mesh.faceOffsets.size()!=mesh.owner.size()+1 || mesh.faceOffsets.empty()
                || mesh.faceOffsets.front()!=0
                || mesh.faceOffsets.back()!=static_cast<int>(mesh.facePoints.size())) return false;
            for (std::size_t i=1;i<mesh.faceOffsets.size();++i)
                if (mesh.faceOffsets[i]<mesh.faceOffsets[i-1]+3) return false;
            return true;
        };
        if ((!topologyValid(solid) || (!gasCandidates.empty() && !topologyValid(gas))))
            return errorAt(error,"invalid interface face CSR",-1);
        if ((!gasCandidates.empty() && gasCandidates.size()!=count))
            return errorAt(error,"nonconformal interface face counts",-1);
        if ((solid.faceOffsets.size()!=solid.owner.size()+1
            || solid.areaVectors.size()!=solid.owner.size()
            || solid.neighbour.size()!=solid.owner.size()))
            return errorAt(error,"incomplete base interface geometry",-1);
        std::vector<Vec3> normal(solid.points.size());
        std::vector<Real> weight(solid.points.size(),0);
        std::set<int> baseFaces, candidates;
        for (std::size_t i=0;i<count;++i) {
            const int face=solidFaces[i];
            if ((face<0 || face>=static_cast<int>(solid.owner.size())
                || solid.neighbour[face]>=0 || !baseFaces.insert(face).second))
                return errorAt(error,"invalid base interface face",i);
            const Real area=mag(solid.areaVectors[face]);
            if ((!finite(area) || area<=0)) return errorAt(error,"invalid base face area",i);
            for (int k=solid.faceOffsets[face];k<solid.faceOffsets[face+1];++k) {
                const int vertex=solid.facePoints[k];
                if ((vertex<0 || vertex>=static_cast<int>(solid.points.size())))
                    return errorAt(error,"invalid base interface vertex",i);
                normal[vertex]+=solid.areaVectors[face];
                weight[vertex]+=area;
            }
        }
        std::vector<int> faces(count,-1), forward(solid.points.size(),-1);
        if (gasCandidates.empty()) {
            mappedGasFaces.swap(faces);solidToGas.swap(forward);error.clear();return true;
        }
        if ((gas.faceOffsets.size()!=gas.owner.size()+1 || gas.neighbour.size()!=gas.owner.size()
            || gas.areaVectors.size()!=gas.owner.size()))
            return errorAt(error,"incomplete gas interface geometry",-1);
        for (int face:gasCandidates) {
            if ((face<0 || face>=static_cast<int>(gas.owner.size())
                || gas.neighbour[face]>=0 || !candidates.insert(face).second))
                return errorAt(error,"invalid/duplicate gas interface candidate",face);
            const Real area=mag(gas.areaVectors[face]);
            if ((!finite(area) || area<=0))
                return errorAt(error,"invalid gas interface area",face);
        }
        for (std::size_t vertex=0;vertex<weight.size();++vertex) if (weight[vertex]>0)
            if ((!(mag(normal[vertex])>0))) return errorAt(error,"cancelling base vertex normals",vertex);
        std::vector<int> reverse(gas.points.size(),-1);
        std::set<int> usedFaces;
        const Real tolerance=1e-9*maxValue(meshScale(solid.points),meshScale(gas.points));
        for (std::size_t i=0;i<count;++i) {
            const int base=solidFaces[i], begin=solid.faceOffsets[base];
            const int vertices=solid.faceOffsets[base+1]-begin;
            int faceMatch=-1;
            std::vector<int> matchedVertices;
            for (int candidate:gasCandidates) {
                if ((usedFaces.count(candidate)
                    || gas.faceOffsets[candidate+1]-gas.faceOffsets[candidate]!=vertices
                    || dot(solid.areaVectors[base],gas.areaVectors[candidate])>=0)) continue;
                std::vector<int> candidateVertices(vertices,-1), localPositions(vertices,-1);
                bool valid=true;
                for (int k=0;k<vertices && valid;++k) {
                    const int sv=solid.facePoints[begin+k];
                    const Vec3 expected=solid.points[sv];
                    for (int j=0;j<vertices;++j) {
                        const int gv=gas.facePoints[gas.faceOffsets[candidate]+j];
                        if ((gv<0 || gv>=static_cast<int>(gas.points.size()))) {valid=false;break;}
                        if (mag(gas.points[gv]-expected)<=tolerance) {
                            if (candidateVertices[k]>=0) {valid=false;break;}
                            candidateVertices[k]=gv;localPositions[k]=j;
                        }
                    }
                    valid=valid && candidateVertices[k]>=0;
                }
                for (int k=0;k<vertices&&valid;++k)
                    valid=localPositions[(k+1)%vertices]==(localPositions[k]+vertices-1)%vertices;
                if (!valid) continue;
                if ((faceMatch>=0)) return errorAt(error,"ambiguous conforming interface face",i);
                faceMatch=candidate;matchedVertices.swap(candidateVertices);
            }
            if (faceMatch<0) {return errorAt(error,"nonmatching interface vertices",i);}
            faces[i]=faceMatch;usedFaces.insert(faceMatch);
            for (int k=0;k<vertices;++k) {
                const int sv=solid.facePoints[begin+k],gv=matchedVertices[k];
                if (((forward[sv]>=0 && forward[sv]!=gv) || (reverse[gv]>=0 && reverse[gv]!=sv)))
                    return errorAt(error,"inconsistent shared interface vertex topology",i);
                forward[sv]=gv;reverse[gv]=sv;
            }
        }
        mappedGasFaces.swap(faces);solidToGas.swap(forward);error.clear();return true;
    }
    bool mapConformalInterface(const HostMesh& gas,const HostMesh& solid,const std::vector<int>& faces,
        const std::vector<int>& candidates,std::vector<int>& mapped,
        std::vector<int>& vertices,std::string& error) {
        return mapConformalInterfaceImpl(gas,solid,faces,candidates,mapped,vertices,error);
    }
    bool assembleTrajectorySurface(const HostMesh& oldGas,const HostMesh& oldSolid,
        const SurfaceMesh& reference,const HostMesh& gas,const HostMesh& solid,
        Real dt,SurfaceMesh& output,std::string& error,const Tolerances& tolerances,bool* numericalFailure) {
        if(numericalFailure)*numericalFailure=true;

        if ((!(dt>0) || !finite(dt))) return errorAt(error,"invalid surface trajectory interval",-1);
        const int ns=static_cast<int>(reference.solidFace.size());
        if ((reference.gasFace.size()!=reference.solidFace.size()
            || !reference.gasMapOffsets.empty() || !reference.gasMapFaces.empty() || !reference.gasMapWeights.empty()))
            return errorAt(error,"nonconformal/invalid trajectory surface mapping unsupported",-1);
        if ((!sameMeshConnectivity(oldSolid,solid) || !sameMeshConnectivity(oldGas,gas)))
            return errorAt(error,"surface trajectory topology change unsupported",-1);
        std::set<int> usedSolid,usedGas;
        for (int i=0;i<ns;++i) {
            const int f=reference.solidFace[i],g=reference.gasFace[i];
            if ((f<0 || f>=static_cast<int>(solid.owner.size()) || solid.neighbour[f]>=0
                || g<-1 || g>=static_cast<int>(gas.owner.size()) || (g>=0 && gas.neighbour[g]>=0)
                || !usedSolid.insert(f).second || (g>=0 && !usedGas.insert(g).second)))
                return errorAt(error,"invalid/duplicate trajectory surface face",i);
            if ((g>=0 && (oldSolid.faceOffsets[f+1]-oldSolid.faceOffsets[f]
                !=oldGas.faceOffsets[g+1]-oldGas.faceOffsets[g])))
                return errorAt(error,"nonconformal trajectory surface topology unsupported",i);
        }
        SurfaceMesh surface = reference;
        surface.oldArea.resize(ns);
        surface.area.resize(ns);
        surface.centre.resize(ns);
        surface.normal.resize(ns);
        surface.meshVelocity.resize(ns);
        surface.baseVelocity.resize(ns);
        surface.gasDistance.resize(ns);
        surface.solidDistance.resize(ns);
        for (int i = 0; i<ns; ++i) {
            int f = reference.solidFace[i];
            const auto pack=[](Vec3 v){return ugkp::gpu::geometry::Point{v.x,v.y,v.z};};
            const auto unpack=[](ugkp::gpu::geometry::Point v){return Vec3{v.x,v.y,v.z};};
            const int g=reference.gasFace[i];
            const auto value=ugkp::gpu::geometry::surfaceFaceGeometry(pack(oldSolid.areaVectors[f]),pack(oldSolid.faceCentres[f]),
                pack(solid.areaVectors[f]),pack(solid.faceCentres[f]),pack(solid.cellCentres[solid.owner[f]]),g>=0,
                g>=0?pack(gas.areaVectors[g]):ugkp::gpu::geometry::Point{},g>=0?pack(gas.faceCentres[g]):ugkp::gpu::geometry::Point{},
                g>=0?pack(gas.cellCentres[gas.owner[g]]):ugkp::gpu::geometry::Point{},dt);
            surface.oldArea[i]=value.oldArea;surface.area[i]=value.area;surface.centre[i]=unpack(value.centre);
            surface.normal[i]=unpack(value.normal);surface.meshVelocity[i]=unpack(value.velocity);
            surface.solidDistance[i]=value.solidDistance;surface.gasDistance[i]=value.gasDistance;
            if ((!(surface.solidDistance[i]>0) || (g >= 0 && !(surface.gasDistance[i]>0))))return errorAt(error,
                "nonpositive interface normal distance", i);
        }
        std::vector<SurfaceEdge> edges;
        if (!surfaceEdges(oldSolid, reference, edges, error,numericalFailure))return false;
        bool emptySolid=false;
        for(auto kind:oldSolid.boundaryKind)emptySolid=emptySolid || kind==BoundaryKind::Empty;
        surface.edgeOwner.clear();
        surface.edgeNeighbour.clear();
        surface.edgeLength.clear();
        surface.edgeConormal.clear();
        surface.sweptEdgeArea.clear();
        surface.edgeOwnerOffset.clear();
        surface.edgeNeighbourOffset.clear();
        const Real edgeMeshScale=edges.empty()?Real(0):meshScale(oldSolid.points);
        std::vector<geometry_device::backend::SurfaceEdge> deviceEdges;deviceEdges.reserve(edges.size());
        for(const auto& e:edges)deviceEdges.push_back({e.a,e.b,reference.solidFace[e.owner],
            e.neighbour>=0?reference.solidFace[e.neighbour]:-1,e.neighbourA,e.neighbourB});
        const auto values=geometry_device::workspace().surfaceEdges(geometry_device::faceTopology(oldSolid),
            geometry_device::pack(oldSolid.points),geometry_device::pack(solid.points),deviceEdges,emptySolid,0,edgeMeshScale);
        for(std::size_t i=0;i<edges.size();++i){const auto& edge=edges[i];const auto& value=values[i];
            if(value.invalid==1)return errorAt(error,"degenerate surface edge conormal",edge.owner);
            surface.edgeOwnerOffset.push_back(geometry_device::unpack(value.ownerOffset));
            surface.edgeNeighbourOffset.push_back(geometry_device::unpack(value.neighbourOffset));
            surface.edgeOwner.push_back(edge.owner);surface.edgeNeighbour.push_back(edge.neighbour);
            surface.edgeLength.push_back(value.length);surface.edgeConormal.push_back(geometry_device::unpack(value.conormal));
            if(value.invalid==2)return errorAt(error,"degenerate moving surface hinge",edge.owner);
            if(!value.converged)geometryWarning(tolerances.diagnostics,value.residual,value.tolerance,edge.owner,false);
            surface.sweptEdgeArea.push_back(value.sweep);
        }
        output=std::move(surface); error.clear(); return true;
    }
    bool rebuildTrajectorySurfaceImpl(const HostMesh& acceptedGas,const HostMesh& acceptedSolid,
        const SurfaceMesh& reference,const HostMesh& gasEndpoint,const HostMesh& solidEndpoint,
        Real dt,SurfaceMesh& output,std::string& error,const Tolerances& tolerances,bool* numericalFailure) {
        if(numericalFailure)*numericalFailure=true;

        if ((!(dt>0) || !finite(dt))) return errorAt(error,"invalid surface trajectory interval",-1);
        if ((reference.gasFace.size()!=reference.solidFace.size()
            || !reference.gasMapOffsets.empty() || !reference.gasMapFaces.empty() || !reference.gasMapWeights.empty()))
            return errorAt(error,"nonconformal/invalid trajectory surface mapping unsupported",-1);
        HostMesh oldSolid=acceptedSolid,oldGas=acceptedGas,endSolid=solidEndpoint,endGas=gasEndpoint;
        if (!rebuildGeometryImpl(oldSolid,error,numericalFailure,tolerances.diagnostics) || !rebuildGeometryImpl(oldGas,error,numericalFailure,tolerances.diagnostics)
            || !rebuildGeometryImpl(endSolid,error,numericalFailure,tolerances.diagnostics,false) || !rebuildGeometryImpl(endGas,error,numericalFailure,tolerances.diagnostics,false)) return false;
        if ((!sameMeshConnectivity(oldSolid,endSolid) || !sameMeshConnectivity(oldGas,endGas)))
            return errorAt(error,"surface trajectory topology change unsupported",-1);
        HostMesh solid,gas; std::vector<Real> actual;
        if (!makeStageGeometryImpl(oldSolid,endSolid.points,dt,solid,actual,error,tolerances,numericalFailure,false)
            || !makeStageGeometryImpl(oldGas,endGas.points,dt,gas,actual,error,tolerances,numericalFailure,false)) return false;
        return assembleTrajectorySurface(oldGas,oldSolid,reference,gas,solid,dt,output,error,tolerances,numericalFailure);
    }
    bool rebuildGeometry(HostMesh& m,std::string& e,ugkp::diagnostics::DeviceContext* diagnostics) {return rebuildGeometryImpl(m,e,nullptr,diagnostics);}
    bool makeStageAreaVectors(const HostMesh& m,const std::vector<Vec3>& p,std::vector<Vec3>& a,std::string& e) {
        return makeStageAreaVectorsImpl(m,p,a,e,nullptr);
    }
    bool makeStageGeometry(const HostMesh& m,const std::vector<Vec3>& p,double dt,HostMesh& out,
        std::vector<double>& sweep,std::string& e,const Tolerances& tol,bool* numericalFailure) {
        return makeStageGeometryImpl(m,p,dt,out,sweep,e,tol,numericalFailure);
    }
    bool rebuildTrajectorySurface(const HostMesh& ag,const HostMesh& as,const SurfaceMesh& ref,
        const HostMesh& g,const HostMesh& so,Real dt,SurfaceMesh& out,std::string& e,const Tolerances& tol,bool* numericalFailure) {
        return rebuildTrajectorySurfaceImpl(ag,as,ref,g,so,dt,out,e,tol,numericalFailure);
    }

    bool rebuildTrajectorySurface(const HostState& base,const HostMesh& gas,const HostMesh& solid,
        Real interval,SurfaceMesh& output,std::string& error,const Tolerances& tolerances,bool* numericalFailure) {
        return rebuildTrajectorySurface(base.gasMesh,base.solidMesh,base.surface,gas,solid,interval,output,error,tolerances,numericalFailure);
    }
    bool moveCoupledMeshesConstrainedImpl(const HostState& accepted, const std::vector<SurfaceFront>& previousFront, const std::vector<SurfaceFront>& candidateFront,
        const std::vector<Real>& solidTargets, std::size_t materialCellCount, Real dt, HostMesh& gasOut, HostMesh& solidOut,
        SurfaceMesh& surfaceOut, SweepConstraintReport& report, std::string& error,
        const SweepConstraintControls& controls, const Tolerances& tolerances,bool* numericalFailure,CoupledMeshSweeps* sweeps) {
        report=SweepConstraintReport{};
        if(numericalFailure)*numericalFailure=true;

        if ((!finite(dt) || dt <= 0))return errorAt(error, "invalid coupled motion interval", -1);
        const auto& reference = accepted.surface;
        const int ns = static_cast<int>(reference.solidFace.size());
        if ((!reference.gasMapOffsets.empty() || !reference.gasMapFaces.empty()
            || !reference.gasMapWeights.empty()))return errorAt(error,
            "nonconformal coupled surface mapping not implemented", -1);
        if ((reference.gasFace.size() != reference.solidFace.size()
            || solidTargets.size() != reference.solidFace.size()
            || candidateFront.size() != reference.solidFace.size()
            || previousFront.size() != reference.solidFace.size()))return errorAt(error,
            "coupled surface/front size mismatch", -1);
        HostMesh oldSolid = accepted.solidMesh, oldGas = accepted.gasMesh;
        if (!rebuildGeometryImpl(oldSolid,error,numericalFailure,tolerances.diagnostics) || !rebuildGeometryImpl(oldGas,error,numericalFailure,tolerances.diagnostics))return false;
        if (ns == 0) {
            CoupledMeshSweeps actual;HostMesh gas,solid;
            const auto& endpoint=controls.solidEndpoint?*controls.solidEndpoint:oldSolid.points;
            if(!makeStageGeometryImpl(oldGas,oldGas.points,dt,gas,actual.gas,error,tolerances,numericalFailure)
                ||!makeStageGeometryImpl(oldSolid,endpoint,dt,solid,actual.solid,error,tolerances,numericalFailure))return false;
            if(sweeps)*sweeps=std::move(actual);
            gasOut=std::move(gas); solidOut=std::move(solid); surfaceOut = reference;
            report.status=SweepConstraintStatus::Success;
            return true;
        }
        std::vector<int> gasCandidates;
        for (int i=0;i<ns;++i)
            if (reference.gasFace[i]>=0) gasCandidates.push_back(reference.gasFace[i]);
        std::vector<int> mappedGasFaces,solidToGas;
        if (!mapConformalInterfaceImpl(oldGas,oldSolid,reference.solidFace,
            gasCandidates,mappedGasFaces,solidToGas,error,numericalFailure))return false;
        if ((mappedGasFaces!=reference.gasFace))
            return errorAt(error,"coupled face identity differs from canonical correspondence",-1);
        std::vector<unsigned char> fixedSolid, fixedGas;
        fixedPhysicalBoundaries(oldGas, fixedGas);
        std::vector<int> movingSolidFaces,movingGasFaces;
        for(int i=0;i<ns;++i)if(!controls.restrictMotionToAblatingFaces||reference.ablating.empty()||reference.ablating[i]){
            movingSolidFaces.push_back(reference.solidFace[i]);if(reference.gasFace[i]>=0)movingGasFaces.push_back(reference.gasFace[i]);}
        HostMesh gas,solid;
        std::vector<Real> gasSweeps,solidSweeps;
        std::unique_ptr<ugkp::gpu::geometry::InterfaceGasStage> gasPointMotion;
        std::vector<std::set<int>> gasPointAdjacency;empty_detail::Extrusion gasExtrusion;
        bool gasMotionTopologyReady=false,gasHasEmpty=false;
        auto prepareGas=[&](std::string& failure){
            using namespace ugkp::gpu::geometry;
            if(!gasMotionTopologyReady){
                gasPointAdjacency.resize(oldGas.points.size());
                for(std::size_t f=0;f<oldGas.owner.size();++f){
                    gasHasEmpty=gasHasEmpty||(f<oldGas.boundaryKind.size()&&oldGas.boundaryKind[f]==BoundaryKind::Empty);
                    const int lo=oldGas.faceOffsets[f],hi=oldGas.faceOffsets[f+1];
                    for(int k=lo;k<hi;++k){const int a=oldGas.facePoints[k],b=oldGas.facePoints[k+1==hi?lo:k+1];
                        gasPointAdjacency[a].insert(b);gasPointAdjacency[b].insert(a);}
                }
                if(gasHasEmpty&&!empty_detail::build(oldGas,gasExtrusion,failure))return false;
                gasMotionTopologyReady=true;
            }
            if(!gasPointMotion){
                InterfaceGasStageDefinition stageDefinition;auto& definition=stageDefinition.motion;auto& gasDefinition=definition.gas;
                auto gasTopology=geometry_device::meshTopology(oldGas);
                gasDefinition.topology=std::move(gasTopology.topology);gasDefinition.points=geometry_device::pack(oldGas.points);
                gasDefinition.fixed=fixedGas;gasDefinition.geometricTolerance=controls.harmonicRelativeTolerance*meshScale(oldGas.points);
                std::vector<int> gasSideFaces;
                if(!slidingBoundaries(oldGas,movingGasFaces,gasDefinition.fixed,gasDefinition.slide,gasSideFaces,gasHasEmpty?&gasExtrusion:nullptr,failure,controls.solidEndpoint!=nullptr))return false;
                geometry_device::adjacency(gasPointAdjacency,gasDefinition.offsets,gasDefinition.neighbours);
                if(controls.solidEndpoint){
                    // Penalise predicted normal strain along each edge to a prescribed
                    // vertex. For a normal edge the half-edge is the first-layer
                    // centre distance. A tangential edge carries no normal penalty.
                    constexpr Real strainScale=0.01;
                    auto& stiffness=gasDefinition.wallEdgeStiffness;
                    const auto& row=gasDefinition.offsets;
                    const auto& col=gasDefinition.neighbours;
                    stiffness.assign(col.size(),1);
                    for(int i=0;i<ns;++i){
                        const int f=reference.gasFace[i],s=reference.solidFace[i];
                        if(f<0)continue;
                        const Vec3 normal=normalized(oldGas.areaVectors[f]);
                        const Real height=dot(oldGas.faceCentres[f]-oldGas.cellCentres[oldGas.owner[f]],normal);
                        if(!(height>0))return errorAt(failure,"invalid gas first-layer height",f);
                        for(int k=oldSolid.faceOffsets[s];k<oldSolid.faceOffsets[s+1];++k){
                            const int p=oldSolid.facePoints[k],g=solidToGas[p];
                            if(g<0)continue;
                            const Vec3 dx=(*controls.solidEndpoint)[p]-oldSolid.points[p];
                            const Real drive=2*absValue(dot(dx,normal))/strainScale;
                            if(drive==0)continue;
                            // The projected harmonic solve visits free rows only.
                            // Max over incident faces avoids averaging away a corner.
                            for(int j=row[g];j<row[g+1];++j){
                                const int q=col[j];
                                if(gasDefinition.fixed[q])continue;
                                const Vec3 e=oldGas.points[q]-oldGas.points[g];
                                const Real length2=dot(e,e);
                                if(!(length2>0))return errorAt(failure,"zero-length motion edge",q);
                                const auto end=col.begin()+row[q+1];
                                const auto jt=std::lower_bound(col.begin()+row[q],end,g);
                                if(jt==end||*jt!=g)return errorAt(failure,"asymmetric motion adjacency",q);
                                auto& scale=stiffness[jt-col.begin()];
                                scale=std::max(scale,1+drive*absValue(dot(e,normal))/length2);
                            }
                        }
                    }
                }
                gasDefinition.harmonicMaximumIterations=controls.harmonicMaximumIterations;
                definition.solidTopology=geometry_device::faceTopology(oldSolid);definition.oldSolid=geometry_device::pack(oldSolid.points);
                definition.solidFaces=reference.solidFace;definition.solidToGas=solidToGas;
                if(gasHasEmpty){definition.emptyAxis=gasExtrusion.axis;definition.emptyMate=gasExtrusion.mate;}
                stageDefinition.wallFaces=std::move(gasTopology.walls);stageDefinition.periodicPartner=oldGas.periodicPartner;
                gasPointMotion.reset(new InterfaceGasStage(stageDefinition));
            }
            return true;
        };
        DeviceGasStage graphGas=[&](std::string& failure){return prepareGas(failure)?gasPointMotion.get():nullptr;};
        auto buildGas=[&](const HostMesh& trialSolid,
            const geometry_device::backend::LocalFrameStageView& residentSolid,bool fromGraph,
            std::string& failure,ugkp::diagnostics::DeviceContext* diagnostics,bool&) {
            using namespace ugkp::gpu::geometry;
            if(!prepareGas(failure))return false;
            const auto certified=controls.solidEndpoint
                ?gasPointMotion->solveBorrowed(controls.deviceSolidEndpoint,{dt,tolerances.absoluteGeometry,tolerances.relativeGeometry})
                :fromGraph?gasPointMotion->collect():gasPointMotion->solveBorrowed(residentSolid.points,
                {dt,tolerances.absoluteGeometry,tolerances.relativeGeometry});
            const auto& result=certified.motion;
            using Failure=InterfaceGasMotionFailure;
            switch(result.status.failure){
                case Failure::None:break;
                case Failure::EmptyFreePoint:return empty_detail::reject(failure,"Empty layer pair has inconsistent prescribed motion");
                case Failure::EmptyNormal:return empty_detail::reject(failure,"nonzero normal input displacement");
                case Failure::EmptyPair:return empty_detail::reject(failure,"paired prescribed displacements differ");
                case Failure::NonfiniteFixed:return errorAt(failure,"nonfinite prescribed motion",result.status.index);
                case Failure::IsolatedPoint:return errorAt(failure,"isolated mesh point",result.status.index);
                case Failure::NoAnchor:return errorAt(failure,"harmonic motion lacks Dirichlet anchor",-1);
                case Failure::Harmonic:return errorAt(failure,result.status.harmonic.errorKind==1?"zero-length motion edge":"nonfinite harmonic displacement",result.status.index);
            }
            if(!geometry_device::publishInterfaceStage(oldGas,certified,gas,gasSweeps,failure,diagnostics))return false;
            return true;
        };



        if(controls.solidEndpoint){
            bool numerical=false;
            if(!makeStageGeometryImpl(oldSolid,*controls.solidEndpoint,dt,solid,solidSweeps,error,tolerances,numericalFailure)
                ||!buildGas(solid,{},false,error,tolerances.diagnostics,numerical)){
                report.status=SweepConstraintStatus::InvalidTrajectory;return false;
            }
            report.status=SweepConstraintStatus::Success;
        }else{
            fixedPhysicalBoundaries(oldSolid, fixedSolid);
            std::vector<Vec3> displacement(oldSolid.points.size()),directions(oldSolid.points.size());
            std::vector<geometry_device::backend::BoundaryMotionFace> motionFaces;motionFaces.reserve(ns);
            if(!controls.restrictMotionToAblatingFaces&&!accepted.solidSweepRemainder.empty()
                &&accepted.solidSweepRemainder.size()!=solidTargets.size())
                return errorAt(error,"thermal expansion swept-volume remainder layout mismatch",-1);
            for (int i = 0; i<ns; ++i) {
                int f = reference.solidFace[i], g = reference.gasFace[i];
                if ((f<0 || f >= static_cast<int>(oldSolid.owner.size()) || g<-1
                    || g >= static_cast<int>(oldGas.owner.size()) || oldSolid.neighbour[f] >= 0 || (g >= 0
                    && oldGas.neighbour[g] >= 0)))return errorAt(error, "invalid coupled physical face", i);
                const auto& old = previousFront[i];
                const auto& now = candidateFront[i];
                Vec3 n = normalized(oldSolid.areaVectors[f]);
                if ((!finite(now.solidFront) || !finite(old.solidFront)
                    || !finite(now.baseVelocity)))return errorAt(error, "invalid coupled front data", i);
                if ((absValue(dot(Vec3{now.baseVelocity.x,now.baseVelocity.y,now.baseVelocity.z}, n))>1e-12*maxValue(1,
                    mag(now.baseVelocity))))return errorAt(error,
                    "normal moving support requires separate support trajectory (unsupported)", i);
                // Thermal volume, quadrature and points use geometry precision. Feeding
                // the seed through a stored physical velocity can lose several geometry ULPs.
                const Real normalDisplacement=controls.restrictMotionToAblatingFaces
                    ?Real(now.solidFront)-Real(old.solidFront)
                    :(solidTargets[i]+(accepted.solidSweepRemainder.empty()?Real(0):accepted.solidSweepRemainder[i]))
                        /mag(oldSolid.areaVectors[f]);
                motionFaces.push_back({f,0,normalDisplacement,
                    {now.baseVelocity.x,now.baseVelocity.y,now.baseVelocity.z}});
            }
            if(oldSolid.boundaryPatch.size()!=oldSolid.owner.size())return errorAt(error,"boundary patch identity missing",-1);
            std::vector<int> sidePatches(oldSolid.owner.size(),-1);
            for(std::size_t f=0;f<sidePatches.size();++f)
                if(oldSolid.neighbour[f]<0&&oldSolid.boundaryKind[f]!=BoundaryKind::Interface)sidePatches[f]=oldSolid.boundaryPatch[f];
            const auto motion=geometry_device::workspace().boundaryMotion(geometry_device::faceTopology(oldSolid),
                oldSolid.points.size(),geometry_device::pack(oldSolid.areaVectors),motionFaces,sidePatches,dt);
            for(std::size_t p=0;p<motion.size();++p){displacement[p]=geometry_device::unpack(motion[p].displacement);
                directions[p]=geometry_device::unpack(motion[p].direction);
                if(motion[p].weight>0)fixedSolid[p]=1;}
            if(controls.restrictMotionToAblatingFaces&&!reference.ablating.empty()){
                if(reference.ablating.size()!=std::size_t(ns))return errorAt(error,"surface ablation mask size mismatch",-1);
                for(int i=0;i<ns;++i)if(!reference.ablating[i]){
                    if(solidTargets[i]!=0)return errorAt(error,"fixed conjugate face has material recession",i);
                    const int f=reference.solidFace[i];
                    for(int k=oldSolid.faceOffsets[f];k<oldSolid.faceOffsets[f+1];++k){
                        const int v=oldSolid.facePoints[k];displacement[v]={};directions[v]={};fixedSolid[v]=1;
                    }
                }
            }
            bool solidHasEmpty=false;for(auto kind:oldSolid.boundaryKind)solidHasEmpty=solidHasEmpty||kind==BoundaryKind::Empty;
            empty_detail::Extrusion solidExtrusion;
            if(solidHasEmpty&&!empty_detail::build(oldSolid,solidExtrusion,error))return false;
            std::vector<ugkp::gpu::geometry::PointSlide> solidSlide;std::vector<int> solidSideFaces;
            if(!slidingBoundaries(oldSolid,movingSolidFaces,fixedSolid,solidSlide,solidSideFaces,solidHasEmpty?&solidExtrusion:nullptr,error))return false;
            SweepConstraintControls materialControls=controls;
            if (materialCellCount!=0) {
                std::vector<Real> limits;
                if ((materialCellCount!=oldSolid.volumes.size())
                    ||!materialSweepResidualLimits(oldSolid,reference.solidFace,limits)
                    ||(!controls.faceVolumeTolerance.empty()&&controls.faceVolumeTolerance.size()!=limits.size()))
                    return errorAt(error,"invalid material swept-volume accuracy ownership",-1);
                for (Real limit:controls.faceVolumeTolerance)if((!finite(limit)||limit<=0))
                    return errorAt(error,"invalid per-face material swept-volume error ceiling",-1);
                if (!controls.faceVolumeTolerance.empty())for(std::size_t i=0;i<limits.size();++i)
                    limits[i]=minValue(limits[i],controls.faceVolumeTolerance[i]);
                materialControls.faceVolumeTolerance=std::move(limits);
            }
            std::vector<Real> solveTargets;
            if(!compensateMaterialSweepTargets(accepted,solidTargets,solveTargets,error,tolerances.diagnostics)){return false;}
            const auto physicalSolveTargets=solveTargets;
            if(!controls.bodyVolume.empty()){
                if(!controls.cellBody||controls.materialFaces!=ns)return errorAt(error,"invalid recession body map",-1);
                auto& groups=materialControls.recessionGroups;
                groups.resize(controls.bodyVolume.size());
                for(int i=0;i<ns;++i)if(reference.ablating.empty()||reference.ablating[i]){
                    const int body=controls.cellBody->at(reference.solidCell[i]);
                    groups.at(body).push_back(i);
                }
                for(auto& group:groups)if(std::none_of(group.begin(),group.end(),
                    [&](int i){return solveTargets[i]!=0;}))group.clear();
                if(std::none_of(groups.begin(),groups.end(),[](const auto& g){return !g.empty();}))groups.clear();
            }
            auto physicalLimits=materialControls.faceVolumeTolerance;
            const Real materialMeshScale=materialCellCount!=0&&!solveTargets.empty()
                ?meshScale(oldSolid.points):Real(0);
            if(materialCellCount!=0)for(std::size_t f=0;f<solveTargets.size();++f){
                const Real requested=controls.absoluteVolumeTolerance+controls.relativeVolumeTolerance*absValue(solveTargets[f]);
                const Real floor=32*std::numeric_limits<Real>::epsilon()*mag(oldSolid.areaVectors[reference.solidFace[f]])*materialMeshScale;
                physicalLimits[f]=minValue(physicalLimits[f],maxValue(requested,floor));
                if(materialControls.recessionGroups.empty()&&controls.restrictMotionToAblatingFaces&&solveTargets[f]!=0){
                    solveTargets[f]+=physicalLimits[f]*.5;
                    materialControls.faceVolumeTolerance[f]=physicalLimits[f]*.5;
                }else materialControls.faceVolumeTolerance[f]=physicalLimits[f];
            }
            std::vector<int> constrainedFaces=reference.solidFace;
            constrainedFaces.insert(constrainedFaces.end(),solidSideFaces.begin(),solidSideFaces.end());
            std::vector<Real> constrainedTargets=solveTargets;constrainedTargets.resize(constrainedFaces.size(),0);
            if(!materialControls.faceVolumeTolerance.empty())
                materialControls.faceVolumeTolerance.resize(constrainedFaces.size(),std::numeric_limits<Real>::max());
            if (!constrainedMotion(oldSolid,constrainedFaces,constrainedTargets,displacement,fixedSolid,directions,
                dt,solid,solidSweeps,report,error,materialControls,buildGas,tolerances,numericalFailure,graphGas,solidSlide)) return false;
            if(materialCellCount!=0){
                report.maximumSweepResidual=0;
                for(std::size_t f=0;f<physicalLimits.size();++f){
                    const Real target=report.projectedTargets.empty()?physicalSolveTargets[f]:report.projectedTargets[f];
                    const Real residual=solidSweeps[reference.solidFace[f]]-target;
                    if(absValue(residual)>physicalLimits[f]){
                        geometryWarning(tolerances.diagnostics,residual,physicalLimits[f],f);
                        if(!controls.restrictMotionToAblatingFaces)
                            return errorAt(error,"thermal expansion physical volume exceeds its tolerance",f);
                    }
                    report.maximumSweepResidual=maxValue(report.maximumSweepResidual,absValue(residual));
                }
            }
        }
        SurfaceMesh surface;
        if (!assembleTrajectorySurface(oldGas,oldSolid,reference,gas,solid,dt,surface,error,tolerances,numericalFailure)) {
            report.status=SweepConstraintStatus::InvalidTrajectory; return false;
        }
        for (int i=0;i<ns;++i) surface.baseVelocity[i]=candidateFront[i].baseVelocity;
        if(sweeps){sweeps->gas=std::move(gasSweeps);sweeps->solid=std::move(solidSweeps);}
        gasOut = std::move(gas);
        solidOut = std::move(solid);
        surfaceOut = std::move(surface);
        error.clear();
        return true;
    }
    bool moveCoupledMeshesConstrained(const HostState& state,const std::vector<SurfaceFront>& front,const std::vector<Real>& targets,
        std::size_t materialCellCount,Real dt,HostMesh& gas,HostMesh& solid,SurfaceMesh& surface,SweepConstraintReport& report,std::string& error,
        const SweepConstraintControls& controls,const Tolerances& tolerances,bool* numericalFailure,CoupledMeshSweeps* sweeps,const std::vector<SurfaceFront>* previousFront) {
        try{return moveCoupledMeshesConstrainedImpl(state,previousFront?*previousFront:state.surfaceFront,front,targets,materialCellCount,dt,gas,solid,surface,report,error,controls,tolerances,numericalFailure,sweeps);}
        catch(const std::bad_alloc&){if(numericalFailure)*numericalFailure=false;throw;}
        catch(const std::length_error&){if(numericalFailure)*numericalFailure=false;throw;}
    }

    bool moveCoupledMeshesConstrained(const HostState& state,const std::vector<SurfaceFront>& front,const std::vector<Real>& targets,
        Real dt,HostMesh& gas,HostMesh& solid,SurfaceMesh& surface,SweepConstraintReport& report,std::string& error,
        const SweepConstraintControls& controls,const Tolerances& tolerances,bool* numericalFailure,CoupledMeshSweeps* sweeps) {
        return moveCoupledMeshesConstrained(state,front,targets,state.solid.size(),dt,gas,solid,surface,report,error,
            controls,tolerances,numericalFailure,sweeps);
    }

    bool moveCoupledMeshes(const HostState& accepted, const std::vector<SurfaceFront>& candidateFront, double dt,
        HostMesh& gasOut, HostMesh& solidOut, SurfaceMesh& surfaceOut, std::string& error,
        const Tolerances& tolerances) {


        if (candidateFront.size()!=accepted.surface.solidFace.size()
            || accepted.surfaceFront.size()!=candidateFront.size())
            return errorAt(error,"coupled surface/front size mismatch",-1);
        HostMesh old=accepted.solidMesh;
        if (!rebuildGeometry(old,error)) return false;
        std::vector<Real> target(candidateFront.size());
        for (std::size_t i=0;i<target.size();++i) {
            const int f=accepted.surface.solidFace[i];
            if (f<0 || f>=static_cast<int>(old.owner.size()))
                return errorAt(error,"invalid coupled physical face",static_cast<int>(i));
            target[i]=mag(old.areaVectors[f])*(candidateFront[i].solidFront-accepted.surfaceFront[i].solidFront);
        }
        SweepConstraintReport report;
        return moveCoupledMeshesConstrained(accepted,candidateFront,target,dt,gasOut,solidOut,surfaceOut,
            report,error,SweepConstraintControls{},tolerances);
    }

}

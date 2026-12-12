#pragma once
#include "FoamCoupledInterfaces.H"
#include "configuration/InputValues.H"
#include "mesh/Geometry.H"
#include "DiagnosticsFoam.H"
#include "DiagnosticsCatalogue.H"
#include "cyclicPolyPatch.H"
#include "emptyPolyPatch.H"
#include <algorithm>
#include <map>
#include <set>

namespace chmt { namespace io {
inline Vec3 point(const Foam::vector& p) {
    return {p.x(), p.y(), p.z()};
}
inline HostMesh importMesh(const Foam::fvMesh& mesh, const Foam::dictionary& properties,
    const Foam::labelList& interfaceIds) {
    Foam::boolList coupled(mesh.boundaryMesh().size(),false);
    for(int patch:interfaceIds)coupled[patch]=true;
    HostMesh out;
    for (const auto& p:mesh.points())out.points.push_back(point(p));
    out.oldPoints = out.points;
    out.referencePoints = out.points;
    const auto& faces = mesh.faces();
    const auto& owners = mesh.faceOwner();
    const auto& neighbours = mesh.faceNeighbour();
    const int nf = faces.size();
    out.faceOffsets.push_back(0);
    out.neighbour.assign(nf, -1);
    out.periodicPartner.assign(nf, -1);
    out.boundaryKind.assign(nf, BoundaryKind::Internal);
    out.boundaryPatch.assign(nf, -1);
    out.boundaryPrimitive.resize(nf);
    out.thermalBoundary.assign(nf,ThermalBoundaryKind::ZeroGradient);
    out.boundarySst.resize(nf);
    for (int f = 0; f<nf; ++f) {
        out.owner.push_back(owners[f]);
        if (f<neighbours.size())out.neighbour[f] = neighbours[f];
        for (auto v:faces[f])out.facePoints.push_back(v);
        out.faceOffsets.push_back(out.facePoints.size());
        out.faceIds.push_back(f);
    }
    const Foam::dictionary* prescribed = properties.subDictPtr("boundaries");
    for (const auto& patch:mesh.boundaryMesh()) {
        for (int i = 0; i<patch.size(); ++i)out.boundaryPatch[patch.start()+i] = patch.index();
        if (Foam::isA<Foam::cyclicPolyPatch>(patch)) {
            const auto& cyclic = Foam::refCast<const Foam::cyclicPolyPatch>(patch);
            require(!cyclic.transform().transforms(),
                "rotational/scaled cyclic patches require a vector-transform backend; only translational cyclic is supported");
            for (int i = 0; i<patch.size(); ++i) {
                const int f = patch.start()+i;
                out.boundaryKind[f] = BoundaryKind::Periodic;
                out.periodicPartner[f] = cyclic.transformGlobalFace(f);
            }
        } else {
            require(!patch.coupled(), "unsupported coupled patch type "+std::string(patch.type()));
            BoundaryKind kind = Foam::isA<Foam::emptyPolyPatch>(patch)?BoundaryKind::Empty:Foam::isA<Foam::wallPolyPatch>(patch)?BoundaryKind::NoSlip:BoundaryKind::Slip;
            if (prescribed && prescribed->found(patch.name()))kind = ugkp::boundary::physicalKind(text(prescribed->subDict(patch.name()), "kind"));
            require(kind!=BoundaryKind::Interface||coupled[patch.index()],
                "unpaired Interface boundary "+std::string(patch.name())+" in "+std::string(mesh.name()));
            if(coupled[patch.index()])kind=BoundaryKind::Interface;
            for (int i = 0; i<patch.size(); ++i)out.boundaryKind[patch.start()+i] = kind;
        }
    }
    std::string error;
    ugkp::diagnostics::DeviceContext diagnostics{};
    const bool rebuilt = rebuildGeometry(out, error,&diagnostics);
    ugkp::diagnostics::dispatch(ugkp::diagnostics::takeSnapshot(diagnostics,ugkp::diagnostics::sourceCatalogue()),ugkp::diagnostics::makeFoamSink());
    require(rebuilt, "mesh import: "+error);
    out.oldVolumes = out.volumes;
    return out;
}
inline std::vector<int> interfaceFaces(const Foam::fvMesh& mesh,const Foam::labelList& ids) {
    std::vector<int> faces;
    std::size_t count=0;
    for(int id:ids)count+=mesh.boundaryMesh()[id].size();
    faces.reserve(count);
    for(int id:ids){
        const auto& patch=mesh.boundaryMesh()[id];
        for(int i=0;i<patch.size();++i)faces.push_back(patch.start()+i);
    }
    return faces;
}
inline void attachCoupledSurface(const Foam::fvMesh& gasSource,const Foam::labelList& fluidIds,
    const Foam::labelList& solidIds,HostState& state) {
    const auto candidates=interfaceFaces(gasSource,fluidIds);
    auto& surface = state.surface;
    require(state.surfaceFront.size() == surface.area.size(),
        "coupled surface requires explicit surface front state");

    std::vector<int> vertices;
    std::string error;
    const bool strictMapping=mapConformalInterface(state.gasMesh, state.solidMesh, surface.solidFace,
        candidates,surface.gasFace,vertices,error);
    require(strictMapping,error);
    Foam::labelList solidForFluid(gasSource.boundaryMesh().size(),-1);
    forAll(fluidIds,i)solidForFluid[fluidIds[i]]=solidIds[i];
    for (std::size_t face = 0; face<surface.gasFace.size(); ++face) {
        const int gasFace = surface.gasFace[face];
        const int patch=state.gasMesh.boundaryPatch[gasFace];
        if(solidForFluid[patch]!=state.solidMesh.boundaryPatch[surface.solidFace[face]])
            throw std::runtime_error("geometric match violates coupledInterfaces for "+
                std::string(gasSource.boundaryMesh()[patch].name()));
        const Vec3 gasArea = state.gasMesh.areaVectors[gasFace];
        const Vec3 gasNormal = normalized(gasArea);
        surface.gasDistance[face] = std::abs(dot( state.gasMesh.cellCentres[state.gasMesh.owner[gasFace]] -state.gasMesh.faceCentres[gasFace], gasNormal));
    }
}
inline SurfaceMesh importSurface(const Foam::fvMesh& source,const HostMesh& geometry,
    const Foam::dictionary& d,const Foam::labelList& solidIds) {
    if(d.found("patch",false,false)||d.found("patches",false,false)
        ||d.found("gasPatch",false,false)||d.found("gasPatches",false,false))
        WarningInFunction << "Ignoring obsolete chmtProperties.surface patch selectors. "
            << "Use solidThermalCoupling.coupledInterfaces only." << Foam::nl;

    SurfaceMesh s;
    s.solidFace=interfaceFaces(source,solidIds);
    Foam::boolList ablating(source.boundaryMesh().size(),false);
    if(d.found("ablatingPatches",false,false)){
        const Foam::wordList active(d.lookup("ablatingPatches",false,false));
        require(!active.empty(),"ablatingPatches cannot be empty");
        for(const auto& name:active){
            const int id=source.boundaryMesh().findPatchID(name);
            require(id>=0 && std::find(solidIds.begin(),solidIds.end(),id)!=solidIds.end(),
                "ablating patch is not coupled: "+std::string(name));
            require(!ablating[id],"duplicate ablating patch "+std::string(name));
            ablating[id]=true;
        }
    }else for(int id:solidIds)ablating[id]=true;
    const PhysicalVec3 base = readPhysicalVector(d, "baseVelocity"), traction = readPhysicalVector(d, "prescribedTopTraction"),
        gradient = readPhysicalVector(d, "prescribedPressureGradient");
    std::map<std::pair<int, int>, std::vector<std::pair<int, std::pair<int, int>>>> edges;
    require(mag(traction)==0 && mag(gradient)==0,"prescribed and gas-computed driving cannot be mixed");
    for (int i=0;i<int(s.solidFace.size());++i) {
        const int f=s.solidFace[i];
        s.ablating.push_back(ablating[geometry.boundaryPatch[f]]);
        const Real area = mag(geometry.areaVectors[f]);
        const Vec3 normal = geometry.areaVectors[f]/area;
        s.solidCell.push_back(geometry.owner[f]);
        s.persistentId.push_back(geometry.faceIds[f]);
        s.area.push_back(area);
        s.oldArea.push_back(area);
        s.centre.push_back(geometry.faceCentres[f]);
        s.normal.push_back(normal);
        s.baseVelocity.push_back(base);
        s.meshVelocity.push_back({});
        s.gasDistance.push_back(0);
        s.solidDistance.push_back(std::abs(dot(geometry.faceCentres[f]-geometry.cellCentres[geometry.owner[f]], normal)));
        s.prescribedTopTraction.push_back(traction);
        s.prescribedPressureGradient.push_back(gradient);
        const auto& face = source.faces()[f];
        for (int k = 0; k<face.size(); ++k) {
            int a = face[k], b = face[(k+1)%face.size()];
            edges[std::minmax(a, b)].push_back({i, {a, b}});
        }
    }

    std::vector<std::map<int, int>> cyclicMaps;
    for (const auto& p:source.boundaryMesh())if (Foam::isA<Foam::cyclicPolyPatch>(p)) {
        const auto& c = Foam::refCast<const Foam::cyclicPolyPatch>(p);
        std::map<int, int> map;
        const auto& own = c.meshPoints();
        const auto& other = c.nbrPatch().meshPoints();
        for (const auto& pair:c.coupledPoints())map[own[pair[0]]] = other[pair[1]];
        cyclicMaps.push_back(std::move(map));
    }
    std::set<std::pair<int, int>> consumed;
    for (const auto& edge:edges) {
        if (consumed.count(edge.first)) {
            continue;
        }
        const auto& adjacent = edge.second;
        require(adjacent.size() <= 2, "nonmanifold film edge");
        int own = adjacent[0].first, neighbour = -1;
        Vec3 neighbourEdge{};
        const int a = adjacent[0].second.first, b = adjacent[0].second.second;
        const Vec3 centre = (geometry.points[a]+geometry.points[b])*.5;
        if (adjacent.size() == 2) {
            neighbour = adjacent[1].first;
            neighbourEdge = centre;
        } else for (const auto& map:cyclicMaps) {
            auto ia = map.find(a), ib = map.find(b);
            if (ia == map.end() || ib == map.end())continue;
            const std::pair<int, int> key = std::minmax(ia->second, ib->second);
            auto match = edges.find(key);
            if (match != edges.end() && key != edge.first && match->second.size() == 1) {
                require(neighbour<0 || neighbour == match->second[0].first, "ambiguous cyclic film seam");
                neighbour = match->second[0].first;
                neighbourEdge = (geometry.points[ia->second]+geometry.points[ib->second])*.5;
                consumed.insert(key);
            }
        }
        const Vec3 tangent = geometry.points[b]-geometry.points[a];
        const Real length = mag(tangent);
        const Vec3 transverse = cross(tangent, s.normal[own]);

        require(length>0 && mag(transverse)>0,"degenerate coupled surface edge");
        Vec3 conormal = normalized(transverse);
        if (dot(conormal, centre-s.centre[own])<0)conormal = -conormal;
        s.edgeOwner.push_back(own);
        s.edgeNeighbour.push_back(neighbour);
        s.edgeLength.push_back(length);
        s.edgeConormal.push_back(conormal);
        s.edgeOwnerOffset.push_back(centre-s.centre[own]);
        s.edgeNeighbourOffset.push_back(neighbour >= 0?neighbourEdge-s.centre[neighbour]:Vec3{});
        s.sweptEdgeArea.push_back(0);
        consumed.insert(edge.first);
    }
    return s;
}
}}

#include "mechanics/Topology.H"
#include "mesh/EmptyExtrusion.H"
#include <algorithm>
#include <iomanip>
#include <map>
#include <numeric>
#include <ostream>
#include <stdexcept>

namespace chmt {
namespace elastic {
namespace {
struct Groups {
    std::vector<int> parent;
    explicit Groups(int n):parent(n){std::iota(parent.begin(),parent.end(),0);}
    int find(int p){while(p!=parent[p]){parent[p]=parent[parent[p]];p=parent[p];}return p;}
    void join(int i,int j){i=find(i);j=find(j);parent[std::max(i,j)]=std::min(i,j);}
};
template<class T> int count(const std::vector<T>& v){
    if(v.size()>std::size_t(std::numeric_limits<int>::max()))throw std::length_error("solid topology exceeds CSR index range");
    return int(v.size());
}
}
// One symbolic pass on import. No geometry-dependent coefficients are assembled here.
Graph build(const HostMesh& m,const SolidMechanicsOptions& options,const std::vector<int>& loaded){
    Graph g;
    const int n=count(m.points),nf=count(m.owner);
    Groups parts(n),tied(n);
    if(std::find(m.boundaryKind.begin(),m.boundaryKind.end(),BoundaryKind::Empty)!=m.boundaryKind.end()){
        empty_detail::Extrusion ext;std::string error;
        if(!empty_detail::build(m,ext,error))throw std::runtime_error(error);
        g.emptyAxis=ext.axis;
        for(int i=0;i<n;++i)tied.join(i,ext.mate[i]);
    }
    auto center=[&](int f){
        Vec3 sum{};
        for(int k=m.faceOffsets[f];k<m.faceOffsets[f+1];++k)sum+=m.points[m.facePoints[k]];
        return sum/double(m.faceOffsets[f+1]-m.faceOffsets[f]);
    };
    g.faces.resize(nf,{-1,-1});
    for(int f=0;f<nf;++f){
        const int start=m.faceOffsets[f],end=m.faceOffsets[f+1];
        for(int k=start+1;k<end;++k)parts.join(m.facePoints[start],m.facePoints[k]);
        if(m.neighbour[f]>=0)continue;
        int mate=m.periodicPartner.empty()?-1:m.periodicPartner[f];
        if(mate<0){
            const int patch=m.boundaryPatch[f];
            if(patch<0||patch>=count(options.boundaries))throw std::runtime_error("missing solid boundary support");
            g.faces[f].patch=patch;continue;
        }
        if(mate<f)continue;
        const Vec3 shift=center(mate)-center(f);
        const double tolerance=1e-8*mag(m.points[m.facePoints[start]]-m.points[m.facePoints[start+1]]);
        for(int k=start;k<end;++k){
            int i=m.facePoints[k],j=m.faceOffsets[mate];
            for(;j<m.faceOffsets[mate+1];++j)
                if(mag(m.points[i]+shift-m.points[m.facePoints[j]])<tolerance)break;
            if(j==m.faceOffsets[mate+1])throw std::runtime_error("solid mechanics requires translational cyclic pairs");
            tied.join(i,m.facePoints[j]);parts.join(i,m.facePoints[j]);
        }
    }
    for(int i=0;i<count(loaded);++i)g.faces.at(loaded[i]).load=i;
    g.row.resize(n);
    std::map<int,std::vector<int>> bodies;
    for(int i=0;i<n;++i){
        const int root=tied.find(i);
        if(i==root){g.row[i]=count(g.representative);g.representative.push_back(i);}
        else g.row[i]=g.row[root];
        bodies[parts.find(i)].push_back(i);
    }
    // Three non-collinear clamped vertices eliminate every rigid mode.
    // Only components without such a support need a device rank analysis.
    std::vector<char> clamped(n);
    for(int f=0;f<nf;++f)if(g.faces[f].patch>=0&&
        options.boundaries[g.faces[f].patch].support==MechanicalBoundary::Support::Fixed)
        for(int k=m.faceOffsets[f];k<m.faceOffsets[f+1];++k)clamped[m.facePoints[k]]=1;
    for(auto& part:bodies){
        const auto& ids=part.second;
        Vec3 center{};for(int i:ids)center+=m.points[i];center=center/double(ids.size());
        double radius=0;
        for(int i:ids)radius=std::max(radius,mag(m.points[i]-center));
        if(!(radius>0))throw std::runtime_error("degenerate solid component");
        int a=-1,b=-1;bool anchored=false;
        for(int i:ids)if(clamped[i]){
            if(a<0)a=i;
            else if(b<0)b=i;
            else if(mag(cross(m.points[i]-m.points[a],m.points[b]-m.points[a]))>1e-10*radius*radius){
                anchored=true;break;
            }
        }
        if(anchored)continue;
        const int start=count(g.members);
        g.members.insert(g.members.end(),ids.begin(),ids.end());
        g.bodies.push_back({start,count(g.members),center,radius});
    }
    const int rows=count(g.representative);
    std::vector<std::vector<Corner>> boundary(rows);
    for(int f=0;f<nf;++f)if(g.faces[f].patch>=0){
        for(int k=m.faceOffsets[f];k<m.faceOffsets[f+1];++k)
            boundary[g.row[m.facePoints[k]]].push_back({f,k});
    }
    std::vector<std::vector<int>> incident(rows);
    std::vector<std::map<int,std::vector<int>>> blocks(rows);
    for(int c=0;c<count(m.volumes);++c){
        std::vector<int> ids;
        const int begin=m.cellFaceOffsets[c],end=m.cellFaceOffsets[c+1];
        for(int k=begin;k<end;++k){
            int f=m.cellFaces[k];
            ids.insert(ids.end(),m.facePoints.begin()+m.faceOffsets[f],m.facePoints.begin()+m.faceOffsets[f+1]);
        }
        std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        const int first=count(g.tets),start=count(g.points);
        for(int i:ids){
            incident[g.row[i]].push_back(count(g.points));
            g.points.push_back(i);g.cellAt.push_back(c);
        }
        for(int k=begin;k<end;++k){
            const int f=m.cellFaces[k],lo=m.faceOffsets[f],hi=m.faceOffsets[f+1];
            std::vector<unsigned char> onFace(ids.size());
            for(int e=lo;e<hi;++e)
                onFace[std::lower_bound(ids.begin(),ids.end(),m.facePoints[e])-ids.begin()]=1;
            for(int e=lo;e<hi;++e){
                int a=m.facePoints[e],b=m.facePoints[e+1==hi?lo:e+1];
                if(m.owner[f]!=c)std::swap(a,b);
                g.tets.push_back({c,f,a,b,count(g.role)});
                for(int i=0;i<count(ids);++i)g.role.push_back(ids[i]==a?2:ids[i]==b?3:onFace[i]);
            }
        }
        g.cells.push_back({start,count(g.points),first,count(g.tets)});
        // Each assembled block gathers an ordered list of cell terms. Negative
        // indices mean transpose; periodic and Empty ties may merge both terms.
        for(int i=0;i<count(ids);++i)for(int j=0;j<=i;++j){
            int u=g.row[ids[i]],v=g.row[ids[j]];
            g.pairs.push_back({c,i,j});const int id=count(g.pairs);
            blocks[u][v].push_back(id);
            if(i!=j)blocks[v][u].push_back(-id);
        }
    }
    g.rows={0};g.blockOffsets={0};g.incidenceOffsets={0};g.cornerOffsets={0};
    for(int i=0;i<rows;++i){
        for(auto& b:blocks[i]){
            g.columns.push_back(b.first);
            g.terms.insert(g.terms.end(),b.second.begin(),b.second.end());
            g.blockOffsets.push_back(count(g.terms));
        }
        g.rows.push_back(count(g.columns));
        g.incidence.insert(g.incidence.end(),incident[i].begin(),incident[i].end());
        g.incidenceOffsets.push_back(count(g.incidence));
        auto& list=boundary[i];
        std::stable_sort(list.begin(),list.end(),[&](Corner a,Corner b){return g.faces[a.face].patch<g.faces[b.face].patch;});
        g.corners.insert(g.corners.end(),list.begin(),list.end());
        g.cornerOffsets.push_back(count(g.corners));
    }
    return g;
}
} // namespace elastic

bool writeSolidMechanics(std::ostream& out,const std::vector<MechanicalField>& fields,std::string& error){
    out<<"cell,ux,uy,uz,sigmaXX,sigmaYY,sigmaZZ,sigmaXY,sigmaYZ,sigmaZX,vonMises\n"<<std::setprecision(16);
    for(std::size_t c=0;c<fields.size();++c){
        const auto& f=fields[c];
        out<<c<<','<<f.displacement.x<<','<<f.displacement.y<<','<<f.displacement.z
            <<','<<f.diagonal.x<<','<<f.diagonal.y<<','<<f.diagonal.z
            <<','<<f.shear.x<<','<<f.shear.y<<','<<f.shear.z<<','<<f.vonMises<<'\n';
    }
    if(!out)error="cannot write solid mechanics fields";
    return bool(out);
}
}

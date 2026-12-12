#include "mechanics/SolidMechanics.H"
#include "materials/Reaction.H"
#include "mesh/EmptyExtrusion.H"
#include <Eigen/Geometry>
#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <stdexcept>

namespace chmt {
namespace {
using V=Eigen::Vector3d;
using M=Eigen::Matrix3d;
using R=Eigen::Matrix<double,6,1>;
using Sparse=Eigen::SparseMatrix<double>;
using Entry=Eigen::Triplet<double>;
V vec(Vec3 x){return {x.x,x.y,x.z};}
Vec3 point(const V& x){return {x.x(),x.y(),x.z()};}
struct Elasticity {
    double mu,lambda;
    explicit Elasticity(const SolidMechanicsOptions& o):
        mu(o.youngModulus/(2*(1+o.poissonRatio))),lambda(2*mu*o.poissonRatio/(1-2*o.poissonRatio)){}
    double thermalModulus()const{return 3*lambda+2*mu;}
    M stress(const M& gradient,double strain)const{
        return mu*(gradient+gradient.transpose())+
            (lambda*gradient.trace()-thermalModulus()*strain)*M::Identity();
    }
};
struct Face {
    std::vector<int> ids;
    V center=V::Zero(),normalArea=V::Zero();
    Face(const HostMesh& mesh,int f,const std::vector<Vec3>& x):
        ids(mesh.facePoints.begin()+mesh.faceOffsets[f],mesh.facePoints.begin()+mesh.faceOffsets[f+1]){
        for(int i:ids)center+=vec(x[i]);
        center/=ids.size();
        for(unsigned k=0;k<ids.size();++k)
            normalArea+=0.5*(vec(x[ids[k]])-center).cross(vec(x[ids[(k+1)%ids.size()]])-center);
    }
    // Integrate the linear trace, distributing the face-centre shape to its vertices.
    std::vector<double> weights(const std::vector<Vec3>& x)const{
        std::vector<double> w(ids.size());
        double sum=0;
        for(unsigned k=0;k<ids.size();++k){
            const int j=(k+1)%ids.size();
            const double area=(vec(x[ids[k]])-center).cross(vec(x[ids[j]])-center).norm();
            w[k]+=area;w[j]+=area;sum+=area;
        }
        if(!(sum>0))throw std::runtime_error("degenerate solid boundary face");
        for(auto& a:w)a=(a/sum+1./ids.size())/3;
        return w;
    }
};
struct Cell {
    std::vector<int> ids;
    std::vector<V> integral;
    double volume=0;
    M gradient(const std::vector<Vec3>& x,const std::vector<Vec3>& reference)const{
        M g=M::Zero();
        for(unsigned k=0;k<ids.size();++k){
            const int i=ids[k];g.noalias()+=vec(x[i]-reference[i])*integral[k].transpose();
        }
        return g/volume;
    }
};
// Conforming linear tetrahedra on a polyhedron. Eliminate the cell and face
// centres by affine interpolation before assembly. Both owners share the trace.
Cell integrate(const HostMesh& mesh,int c,const std::vector<Vec3>& x,std::vector<M>* tensors=nullptr){
    Cell cell;auto& ids=cell.ids;
    const int begin=mesh.cellFaceOffsets[c],end=mesh.cellFaceOffsets[c+1];
    for(int k=begin;k<end;++k){
        const int f=mesh.cellFaces[k];
        ids.insert(ids.end(),mesh.facePoints.begin()+mesh.faceOffsets[f],mesh.facePoints.begin()+mesh.faceOffsets[f+1]);
    }
    std::sort(ids.begin(),ids.end());ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
    const int n=ids.size();
    V center=V::Zero();for(int i:ids)center+=vec(x[i]);
    center/=n;cell.integral.assign(n,V::Zero());
    std::vector<V> grad(n);
    if(tensors)tensors->assign(n*(n+1)/2,M::Zero());
    for(int k=begin;k<end;++k){
        const int f=mesh.cellFaces[k];
        Face face(mesh,f,x);
        const V d=face.center-center;
        for(int& i:face.ids)i=std::lower_bound(ids.begin(),ids.end(),i)-ids.begin();
        for(unsigned l=0;l<face.ids.size();++l){
            int a=face.ids[l],b=face.ids[(l+1)%face.ids.size()];
            if(mesh.owner[f]!=c)std::swap(a,b);
            const V u=vec(x[ids[a]])-center,v=vec(x[ids[b]])-center;
            const V gf=u.cross(v),ga=v.cross(d),gb=d.cross(u);
            const double det=d.dot(gf);
            if(!(det>0))throw std::runtime_error("non-positive solid reference tetrahedron in cell "+std::to_string(c));
            cell.volume+=det/6;
            std::fill(grad.begin(),grad.end(),-(gf+ga+gb)/n);
            for(int i:face.ids)grad[i]+=gf/face.ids.size();
            grad[a]+=ga;grad[b]+=gb;
            int entry=0;
            for(int i=0;i<n;++i){
                cell.integral[i]+=grad[i]/6;
                if(tensors)for(int j=0;j<=i;++j)
                    (*tensors)[entry++].noalias()+=(grad[i]/(6*det))*grad[j].transpose();
            }
        }
    }
    return cell;
}
struct Groups {
    std::vector<int> parent;
    explicit Groups(int n):parent(n){std::iota(parent.begin(),parent.end(),0);}
    int find(int p){while(p!=parent[p]){parent[p]=parent[parent[p]];p=parent[p];}return p;}
    void join(int i,int j){i=find(i);j=find(j);parent[std::max(i,j)]=std::min(i,j);}
};
template<class T> T residual(T q,const std::vector<T>& span){
    for(int pass=0;pass<2;++pass)for(const auto& e:span)q-=q.dot(e)*e;
    return q;
}
template<class T> void extend(std::vector<T>& span,T q){
    if(span.size()==std::size_t(q.size()))return;
    q=residual(q,span);if(q.norm()>1e-10)span.push_back(q.normalized());
}
struct Node {
    std::vector<V> basis;
    int start=0;
};
struct Body {
    std::vector<int> ids;
    V center=V::Zero();
    double radius=0;
    std::vector<R> restrained;
    R mode(V x,V dir)const{
        R r;r<<dir,((x-center)/radius).cross(dir);return r;
    }
};
// Empty extrusion is an exact topological tie, including after roundoff in
// the free-body fit or in the pull-back of a moving material boundary.
void enforceEmpty(const empty_detail::Extrusion& e,const std::vector<Vec3>& x,std::vector<Vec3>& y){
    if(e.axis<0)return;
    for(int i=0;i<int(y.size());++i)if(i<e.mate[i]){
        const int j=e.mate[i];
        V v=0.5*(vec(y[i])+vec(y[j]));
        v[e.axis]=vec(x[i])[e.axis];y[i]=point(v);
        v[e.axis]=vec(x[j])[e.axis];y[j]=point(v);
    }
}
struct Supports {
    empty_detail::Extrusion extrusion;
    std::vector<Node> nodes;
    std::vector<Body> bodies;
    std::vector<V> external;
    int dofs=0;
    void build(const HostMesh& mesh,const std::vector<Vec3>& x,const SolidMechanicsOptions& o){
        const int n=x.size();
        Groups parts(n),tied(n);
        std::vector<std::vector<V>> blocked(n);
        std::map<std::pair<int,int>,V> normals;
        external.assign(n,V::Zero());
        if(std::find(mesh.boundaryKind.begin(),mesh.boundaryKind.end(),BoundaryKind::Empty)!=mesh.boundaryKind.end()){
            std::string error;
            if(!empty_detail::build(mesh,extrusion,error))throw std::runtime_error(error);
            for(int i=0;i<n;++i){
                tied.join(i,extrusion.mate[i]);
                blocked[i].push_back(V::Unit(extrusion.axis));
            }
        }
        for(int f=0;f<int(mesh.owner.size());++f){
            const int start=mesh.faceOffsets[f];
            for(int k=start+1;k<mesh.faceOffsets[f+1];++k)parts.join(mesh.facePoints[start],mesh.facePoints[k]);
            if(mesh.neighbour[f]>=0)continue;
            Face face(mesh,f,x);
            const int mate=mesh.periodicPartner.empty()?-1:mesh.periodicPartner[f];
            if(mate>=0){
                if(mate>f){
                    Face other(mesh,mate,x);
                    for(int i:face.ids){
                        const V target=vec(x[i])-face.center+other.center;
                        auto j=std::find_if(other.ids.begin(),other.ids.end(),[&](int v){
                            return (vec(x[v])-target).norm()<1e-8*std::sqrt(face.normalArea.norm());
                        });
                        if(j==other.ids.end())throw std::runtime_error("solid mechanics requires translational cyclic pairs");
                        tied.join(i,*j);parts.join(i,*j);
                    }
                }
                continue;
            }
            const int patch=mesh.boundaryPatch[f];
            const auto& bc=o.boundaries.at(patch);
            const V force=vec(bc.traction)*face.normalArea.norm()-bc.pressure*face.normalArea;
            const auto w=face.weights(x);
            for(unsigned k=0;k<face.ids.size();++k){
                const int i=face.ids[k];
                external[i]+=w[k]*force;
                if(bc.support==MechanicalBoundary::Support::Fixed)
                    blocked[i]={V::UnitX(),V::UnitY(),V::UnitZ()};
                else if(bc.support==MechanicalBoundary::Support::Roller)
                    normals.try_emplace({i,patch},V::Zero()).first->second+=face.normalArea;
            }
        }
        for(auto& p:normals)extend<V>(blocked[p.first.first],p.second.normalized());
        std::map<int,Body> components;
        for(int i=0;i<n;++i){
            const int root=tied.find(i);
            if(root!=i)for(auto& v:blocked[i])extend(blocked[root],v);
            components[parts.find(i)].ids.push_back(i);
        }
        nodes.resize(n);
        for(auto& item:components){
            auto& body=item.second;
            for(int i:body.ids)body.center+=vec(x[i]);
            body.center/=body.ids.size();
            for(int i:body.ids)body.radius=std::max(body.radius,(vec(x[i])-body.center).norm());
            for(int i:body.ids){
                const int root=tied.find(i);
                if(root!=i){
                    for(int k=0;k<3;++k)extend<R>(body.restrained,
                        body.mode(vec(x[i]),V::Unit(k))-body.mode(vec(x[root]),V::Unit(k)));
                    continue;
                }
                auto& q=blocked[i];
                for(auto& v:q)extend(body.restrained,body.mode(vec(x[i]),v));
                const int count=q.size();
                for(int k=0;k<3;++k)extend<V>(q,V::Unit(k));
                nodes[i].basis.assign(q.begin()+count,q.end());
            }
            // Choose gauges only in the residual rigid nullspace. They are not supports.
            auto gauges=body.restrained;
            while(gauges.size()<6){
                int best=-1,col=-1;double largest=1e-18;R pivot;
                for(int i:body.ids)for(int k=0;k<int(nodes[i].basis.size());++k){
                    R candidate=residual(body.mode(vec(x[i]),nodes[i].basis[k]),gauges);
                    if(candidate.squaredNorm()>largest){
                        largest=candidate.squaredNorm();best=i;col=k;pivot=candidate;
                    }
                }
                if(best<0)throw std::runtime_error("degenerate solid rigid modes");
                gauges.push_back(pivot.normalized());
                auto& q=nodes[best].basis;q.erase(q.begin()+col);
            }
            bodies.push_back(std::move(body));
        }
        for(int i=0;i<n;++i){
            if(tied.find(i)!=i)nodes[i]=nodes[tied.find(i)];
            else {nodes[i].start=dofs;dofs+=nodes[i].basis.size();}
        }
    }
    void removeGauge(const std::vector<Vec3>& x,std::vector<Vec3>& endpoint)const{
        // Pick the minimum displacement among equivalent free-body solutions.
        // Fit only the unconstrained rigid modes, leaving all supports intact.
        for(const auto& body:bodies)if(body.restrained.size()<6){
            Eigen::Matrix<double,6,6> gram=Eigen::Matrix<double,6,6>::Zero();
            R rhs=R::Zero();
            for(const auto& q:body.restrained)gram.noalias()+=q*q.transpose();
            for(int i:body.ids){
                const V u=vec(endpoint[i]-x[i]);
                for(int k=0;k<3;++k){
                    const R row=residual(body.mode(vec(x[i]),V::Unit(k)),body.restrained);
                    gram.noalias()+=row*row.transpose();rhs+=u[k]*row;
                }
            }
            const R fit=residual<R>(gram.ldlt().solve(rhs),body.restrained);
            for(int i:body.ids){
                const V rotation=fit.tail<3>().cross((vec(x[i])-body.center)/body.radius);
                endpoint[i]-=point(fit.head<3>()+rotation);
            }
        }
    }
    void checkBalance(const std::vector<Vec3>& x,const std::vector<V>& loads)const{
        for(auto& body:bodies)if(body.restrained.size()<6){
            R result=R::Zero();double scale=0;
            for(int i:body.ids){result+=body.mode(vec(x[i]),loads[i]);scale+=loads[i].norm();}
            if(residual(result,body.restrained).norm()>1e-6*scale)
                throw std::runtime_error("unbalanced force or torque on a free rigid mode; specify solid supports");
        }
    }
    void addBlock(std::vector<Entry>& entries,int i,int j,const M& block)const{
        const auto& a=nodes[i];const auto& b=nodes[j];
        for(int k=0;k<int(a.basis.size());++k){
            const V row=block.transpose()*a.basis[k];
            for(int l=0;l<int(b.basis.size());++l){
                const int u=a.start+k,v=b.start+l;
                if(i==j&&u<v)continue;
                entries.emplace_back(std::max(u,v),std::min(u,v),row.dot(b.basis[l])*(u==v&&i!=j?2:1));
            }
        }
    }
};
} // namespace

struct SolidMechanics::Implementation {
    std::uint64_t topology=0;
    std::vector<Vec3> reference;
    SolidMechanicsOptions options;
    std::vector<Cell> cells;
    Supports supports;
    Eigen::SimplicialLDLT<Sparse> solver;
    std::vector<int> pattern;
    bool valid=false;
    bool current(const HostMesh& mesh,const std::vector<Vec3>& x,const SolidMechanicsOptions& o)const{
        if(!valid||topology!=mesh.topologyHash||x.size()!=reference.size()||
            options.youngModulus!=o.youngModulus||options.poissonRatio!=o.poissonRatio||
            options.boundaries.size()!=o.boundaries.size())return false;
        for(unsigned i=0;i<o.boundaries.size();++i){
            const auto& a=options.boundaries[i];const auto& b=o.boundaries[i];
            if(a.support!=b.support||a.pressure!=b.pressure||!empty_detail::same(a.traction,b.traction))return false;
        }
        return std::equal(x.begin(),x.end(),reference.begin(),empty_detail::same);
    }
    void assemble(const HostMesh& mesh,const std::vector<Vec3>& x,const SolidMechanicsOptions& o){
        valid=false;reference=x;options=o;topology=mesh.topologyHash;
        supports=Supports{};supports.build(mesh,x,o);
        Elasticity law(o);const int n=supports.dofs;
        std::vector<Entry> entries;
        cells.resize(mesh.volumes.size());entries.reserve(cells.size()*240);
        std::vector<M> tensors;
        for(unsigned c=0;c<cells.size();++c){
            cells[c]=integrate(mesh,c,x,&tensors);
            const auto& ids=cells[c].ids;
            int t=0;
            for(unsigned i=0;i<ids.size();++i)for(unsigned j=0;j<=i;++j){
                const auto& a=tensors[t++];
                supports.addBlock(entries,ids[i],ids[j],law.mu*(a.trace()*M::Identity()+a.transpose())+law.lambda*a);
            }
        }
        if(n){
            Sparse matrix(n,n);matrix.setFromTriplets(entries.begin(),entries.end());
            // Retain symbolic ordering across recession steps with the same reduced DOF graph.
            std::vector<int> graph(matrix.outerIndexPtr(),matrix.outerIndexPtr()+n+1);
            graph.insert(graph.end(),matrix.innerIndexPtr(),matrix.innerIndexPtr()+matrix.nonZeros());
            if(graph!=pattern){solver.analyzePattern(matrix);pattern.swap(graph);}
            solver.factorize(matrix);
            if(solver.info()!=Eigen::Success||!(solver.vectorD().minCoeff()>0))
                throw std::runtime_error("singular or indefinite solid stiffness");
        }
        valid=true;
    }
};
SolidMechanics::SolidMechanics():data_(new Implementation){}
SolidMechanics::~SolidMechanics()=default;
bool SolidMechanics::equilibrium(const HostMesh& mesh,const std::vector<Vec3>& x,
    const SolidMechanicsOptions& o,const std::vector<Real>& strain,const std::vector<int>& faces,
    const std::vector<Vec3>& forces,std::vector<Vec3>& endpoint,std::string& error){
    try{
        if(faces.size()!=forces.size()||x.size()!=mesh.points.size()||mesh.volumes.size()!=strain.size())
            throw std::runtime_error("solid equilibrium field size mismatch");
        auto& d=*data_;
        if(!d.current(mesh,x,o))d.assemble(mesh,x,o);
        const auto& s=d.supports;
        auto loads=s.external;
        for(unsigned f=0;f<faces.size();++f){
            Face face(mesh,faces[f],x);
            auto w=face.weights(x);
            for(unsigned k=0;k<w.size();++k)loads[face.ids[k]]+=w[k]*vec(forces[f]);
        }
        s.checkBalance(x,loads);
        const double modulus=Elasticity(o).thermalModulus();
        for(unsigned c=0;c<strain.size();++c){
            const auto& cell=d.cells[c];const double pressure=modulus*strain[c];
            for(unsigned i=0;i<cell.ids.size();++i)loads[cell.ids[i]]+=pressure*cell.integral[i];
        }
        endpoint=x;
        if(!s.dofs)return true;
        Eigen::VectorXd rhs=Eigen::VectorXd::Zero(s.dofs);
        for(unsigned i=0;i<x.size();++i){
            const auto& node=s.nodes[i];
            for(unsigned j=0;j<node.basis.size();++j)rhs[node.start+j]+=node.basis[j].dot(loads[i]);
        }
        const Eigen::VectorXd u=d.solver.solve(rhs);
        if(!u.allFinite())throw std::runtime_error("nonfinite elastic displacement");
        for(unsigned i=0;i<x.size();++i){
            const auto& node=s.nodes[i];V v=V::Zero();
            for(unsigned j=0;j<node.basis.size();++j)v+=u[node.start+j]*node.basis[j];
            endpoint[i]+=point(v);
        }
        s.removeGauge(x,endpoint);
        enforceEmpty(s.extrusion,x,endpoint);
        return true;
    }catch(const std::exception& e){error=e.what();return false;}
}

// Pull only the ALE repartition/recession back into the stress-free frame.
// Thermal displacement is absolute with respect to that frame, never accumulated.
bool moveMaterialReference(const HostMesh& mesh,const std::vector<Vec3>& receded,
    std::vector<Vec3>& reference,std::string& error){
    try{
        const auto& x=mesh.referencePoints;
        if(x.size()!=mesh.points.size()||x.size()!=receded.size())throw std::runtime_error("incomplete material coordinates");
        std::vector<V> delta(x.size(),V::Zero());
        std::vector<double> weights(x.size());
        for(unsigned c=0;c<mesh.volumes.size();++c){
            auto cell=integrate(mesh,c,x);
            const M F=M::Identity()+cell.gradient(mesh.points,x);
            if(!(F.determinant()>0))throw std::runtime_error("inverted elastic deformation");
            const M inverse=F.inverse();
            for(int i:cell.ids){
                delta[i].noalias()+=cell.volume*inverse*vec(receded[i]-mesh.points[i]);
                weights[i]+=cell.volume;
            }
        }
        reference=x;
        for(unsigned i=0;i<x.size();++i)reference[i]+=point(delta[i]/weights[i]);
        if(std::find(mesh.boundaryKind.begin(),mesh.boundaryKind.end(),BoundaryKind::Empty)!=mesh.boundaryKind.end()){
            empty_detail::Extrusion extrusion;
            if(!empty_detail::build(mesh,extrusion,error))return false;
            enforceEmpty(extrusion,x,reference);
        }
        return true;
    }catch(const std::exception& e){error=e.what();return false;}
}

bool thermalEigenstrain(const HostState& state,const PhysicsConfig& p,std::vector<Real>& strain,std::string& error){
    strain.resize(state.solid.size());
    const auto& motion=p.meshMotion;
    for(unsigned c=0;c<strain.size();++c){
        MaterialPrimitive w;
        if(!recoverMaterial(state.solid[c],state.solidMesh.volumes[c],p,w)){
            error="cannot recover solid temperature for mechanics in cell "+std::to_string(c);return false;
        }
        const double dT=double(w.temperature)-motion.referenceTemperature+double(w.temperatureLow);
        strain[c]=motion.volumetricExpansionCoefficient*dT/3;
    }
    return true;
}
bool writeSolidMechanics(std::ostream& out,const HostState& state,const ModelConfig& model,std::string& error){
    try{
        const auto& mesh=state.solidMesh;const auto& x=mesh.referencePoints;
        std::vector<Real> strain;
        if(!thermalEigenstrain(state,model.physics,strain,error))return false;
        Elasticity law(model.solidMechanics);
        out<<"cell,ux,uy,uz,sigmaXX,sigmaYY,sigmaZZ,sigmaXY,sigmaYZ,sigmaZX,vonMises\n"<<std::setprecision(16);
        for(unsigned c=0;c<strain.size();++c){
            const Cell cell=integrate(mesh,c,x);
            const M sigma=law.stress(cell.gradient(mesh.points,x),strain[c]);
            const M dev=sigma-sigma.trace()/3*M::Identity();
            V u=V::Zero();
            for(int i:cell.ids)u+=vec(mesh.points[i]-x[i]);
            u/=cell.ids.size();
            out<<c<<','<<u.x()<<','<<u.y()<<','<<u.z()<<','<<sigma(0,0)<<','<<sigma(1,1)<<','<<sigma(2,2)
                <<','<<sigma(0,1)<<','<<sigma(1,2)<<','<<sigma(2,0)<<','<<std::sqrt(1.5*dev.squaredNorm())<<'\n';
        }
        return bool(out);
    }catch(const std::exception& e){error=e.what();return false;}
}
} // namespace chmt

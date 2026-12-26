#include "mechanics/Topology.H"
#include "gpu/Buffer.H"
#include "materials/Reaction.H"
#include "../../../common/gpu/ExecutionGraph.cuh"
#include "../../../common/gpu/PolyhedralGeometryMath.H"
#include "../../../common/gpu/CompensatedArithmetic.H"
#include "../../../common/gpu/PinnedTransferQueue.cuh"
#include "../../../common/gpu/WorkPlan.H"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace chmt {
namespace elastic {
using ugkp::gpu::executionGraphDetail::checked;
using Point=ugkp::gpu::geometry::Point;
using Offset=ugkp::gpu::CompensatedValue<EnergyReal>;
using V=Vec3;
struct M { V a,b,c; };
__device__ inline V axis(int i){return {double(i==0),double(i==1),double(i==2)};}
__device__ inline M diag(double x){return {{x,0,0},{0,x,0},{0,0,x}};}
__device__ inline M transpose(M m){return {{m.a.x,m.b.x,m.c.x},{m.a.y,m.b.y,m.c.y},{m.a.z,m.b.z,m.c.z}};}
__device__ inline double trace(M m){return m.a.x+m.b.y+m.c.z;}
__device__ inline M outer(V u,V v){return {v*u.x,v*u.y,v*u.z};}
__device__ inline M operator+(M x,M y){return {x.a+y.a,x.b+y.b,x.c+y.c};}
__device__ inline M operator-(M x,M y){return {x.a-y.a,x.b-y.b,x.c-y.c};}
__device__ inline M operator*(M m,double a){return {m.a*a,m.b*a,m.c*a};}
__device__ inline V operator*(M m,V v){return {dot(m.a,v),dot(m.b,v),dot(m.c,v)};}
__device__ inline M operator*(M x,M y){
    M t=transpose(y);return {t*x.a,t*x.b,t*x.c};
}
__device__ inline void fail(MechanicalReport* r,int code){atomicCAS(&r->failure,0,code);}
__device__ inline M inverse(M m,MechanicalReport* report,int code){
    M cof={cross(m.b,m.c),cross(m.c,m.a),cross(m.a,m.b)};
    const double det=dot(m.a,cof.a);
    if(!(det>0)||!isfinite(det)){fail(report,code);return diag(1);}
    return transpose(cof)*(1/det);
}
__device__ inline V vector(Point p){return {p.x,p.y,p.z};}
struct Shape { V grad[4];double scale; };
struct Mode {double q[6][6];int fixed;};
struct Mesh {
    int nv,nc,nf,nt,np,nr,nnz,nb,axis;
    bool hasSymmetry;
    Cell* cell;Tet* tet;Pair* pair;unsigned char* role;
    int *point,*cellAt,*faceStart,*facePoint,*row,*rep,*cornerStart,*incStart,*inc;
    int *rows,*columns,*blockStart,*terms,*members;
    Body* body;Mode* mode;
    Corner* corners;PatchFace* faces;MechanicalBoundary* bc;
    V *reference,*center,*centerF,*area,*integral,*elasticU,*supportForce;
    Point* endpoint;
    double *volume,*weight,*isotropicSource,*stiffnessRatio;
    M *project,*tensor,*pullback;
    Shape* shape;
    MechanicalField* fields;
    double mu,lambda;
    MechanicalReport* report;
};
struct Step {
    const Offset* temperature;
    const unsigned char* impulse;
    std::size_t stride;
    double shift,alpha,inverseTime;
    const SolidQ* inventory;
    const Real* volumes;
    const PhysicsConfig* physics;
};
struct Control {
    double rho,alpha,beta,target,residual;
    bool verify,zero;
};
struct System {
    int n,nnz,partCount,limit;
    int *rows,*columns;
    double* matrix;M* inverse;
    V *x,*rhs,*r,*p,*z,*ap,*parts;
    Control* ctl;MechanicalReport* report;
};
__device__ inline int index(){return blockIdx.x*blockDim.x+threadIdx.x;}
__global__ void faces(Mesh m){
    int f=index();if(f>=m.nf)return;
    int lo=m.faceStart[f],hi=m.faceStart[f+1];V center{},area{};
    for(int k=lo;k<hi;++k)center+=m.reference[m.facePoint[k]];
    m.centerF[f]=center=center/double(hi-lo);
    if(m.faces[f].patch<0)return;
    double total=0;
    for(int k=lo;k<hi;++k){
        const int j=k+1==hi?lo:k+1;
        const V a=cross(m.reference[m.facePoint[k]]-center,m.reference[m.facePoint[j]]-center);
        area+=a;total+=mag(a);m.weight[k]=mag(a);
    }
    if(!(total>0)){fail(m.report,1);return;}
    m.area[f]=area*0.5;
    double last=m.weight[hi-1];
    for(int k=lo;k<hi;++k){
        const double next=m.weight[k];
        m.weight[k]=((last+next)/total+1./(hi-lo))/3;
        last=next;
    }
}
__global__ void centers(Mesh m){
    int c=index();if(c>=m.nc)return;
    Cell cell=m.cell[c];V x{};
    for(int k=cell.start;k<cell.end;++k)x+=m.reference[m.point[k]];
    m.center[c]=x/double(cell.end-cell.start);
}
// Condense the two interpolated centroid DOFs into four possible vertex roles.
// The gradient numerator is shared by all local stiffness and load integrations.
__global__ void shapes(Mesh m){
    int t=index();if(t>=m.nt)return;
    Tet e=m.tet[t];Cell c=m.cell[e.cell];
    V x=m.center[e.cell],d=m.centerF[e.face]-x,u=m.reference[e.a]-x,v=m.reference[e.b]-x;
    V f=cross(u,v),a=cross(v,d),b=cross(d,u);
    double det=dot(d,f);
    if(!(det>0)||!isfinite(det)){fail(m.report,2);det=1;}
    V base=-(f+a+b)/double(c.end-c.start);
    V side=base+f/double(m.faceStart[e.face+1]-m.faceStart[e.face]);
    m.shape[t]={{base,side,side+a,side+b},1/(6*det)};
}
__global__ void gradients(Mesh m,int entries){
    int k=index();if(k>=entries)return;
    int c=m.cellAt[k];Cell cell=m.cell[c];V integral{};double volume=0;
    for(int t=cell.first;t<cell.last;++t){
        integral+=m.shape[t].grad[m.role[m.tet[t].role+k-cell.start]];
        if(k==cell.start)volume+=1/(36*m.shape[t].scale);
    }
    m.integral[k]=integral/6.;
    if(k==cell.start)m.volume[c]=volume;
}
__global__ void tensors(Mesh m){
    int k=index();if(k>=m.np)return;
    Pair p=m.pair[k];Cell c=m.cell[p.cell];M a{};
    for(int t=c.first;t<c.last;++t){
        auto* role=m.role+m.tet[t].role;
        const Shape& s=m.shape[t];
        a=a+outer(s.grad[role[p.i]],s.grad[role[p.j]])*s.scale;
    }
    m.tensor[k]=diag(m.mu*trace(a))+a*m.lambda+transpose(a)*m.mu;
}

__device__ inline void blockDirection(M& p,V v){
    V t=p*v;
    if(dot(t,t)>1e-20*dot(v,v)){
        t=normalized(t);p=p-outer(t,t);
    }
}
__global__ void supports(Mesh m){
    int i=index();if(i>=m.nr)return;
    M proj=diag(1);V force{},normal{};int patch=-1;bool fixed=false;
    if(m.axis>=0)blockDirection(proj,axis(m.axis));
    for(int k=m.cornerStart[i];k<m.cornerStart[i+1];++k){
        Corner e=m.corners[k];const int id=m.faces[e.face].patch;
        if(id!=patch){blockDirection(proj,normal);normal={};patch=id;}
        auto bc=m.bc[id];V area=m.area[e.face];
        force+=(bc.traction*mag(area)-area*bc.pressure)*m.weight[e.vertex];
        fixed|=bc.support==MechanicalBoundary::Support::Fixed;
        if(bc.support==MechanicalBoundary::Support::Roller)normal+=area;
    }
    blockDirection(proj,normal);
    m.project[i]=fixed||trace(proj)<0.5?M{}:proj;
    m.supportForce[i]=force;
}
__device__ inline M cellGradient(Mesh m,int c){
    Cell cell=m.cell[c];M g{};
    for(int k=cell.start;k<cell.end;++k)g=g+outer(m.elasticU[m.point[k]],m.integral[k]);
    return g*(1/m.volume[c]);
}
__global__ void pullback(Mesh m){
    int c=index();if(c<m.nc)m.pullback[c]=inverse(diag(1)+cellGradient(m,c),m.report,3);
}
__global__ void shiftReference(Mesh m,V* updated,const Point* receded){
    int i=index();if(i>=m.nr)return;
    V sum{};double weight=0;
    for(int k=m.incStart[i];k<m.incStart[i+1];++k){
        int l=m.inc[k],id=m.point[l],c=m.cellAt[l];
        const V dx=vector(receded[id])-vector(m.endpoint[id]);
        sum+=m.pullback[c]*dx*m.volume[c];weight+=m.volume[c];
    }
    if(!(weight>0)){fail(m.report,3);return;}
    V v=sum/weight;
    // The cell-averaged pullback need not preserve a tangent displacement.
    // Only geometric planes constrain the reference shift. Elastic supports
    // and rigid-body gauges act on u and must not pin an eroding boundary.
    if(m.hasSymmetry&&m.cornerStart[i]!=m.cornerStart[i+1]){
        M tangent=diag(1);
        if(m.axis>=0)blockDirection(tangent,axis(m.axis));
        V normal{};int patch=-1;
        for(int k=m.cornerStart[i];k<m.cornerStart[i+1];++k){
            const int face=m.corners[k].face,id=m.faces[face].patch;
            if(!m.bc[id].geometricSymmetry)continue;
            if(id!=patch){blockDirection(tangent,normal);normal={};patch=id;}
            normal+=m.area[face];
        }
        blockDirection(tangent,normal);
        v=tangent*v;
    }else if(m.axis>=0){V n=axis(m.axis);v-=n*dot(n,v);}
    updated[i]=v;
}
__global__ void applyReference(Mesh m,const V* delta){
    int i=index();if(i<m.nv)m.reference[i]+=delta[m.row[i]];
}
CHMT_HD inline bool evolvesMechanically(const ConstitutiveLaw& law){
    return law.enabled()&&(law.variableStiffness()||law.biotCoefficient!=0
        ||law.charExpansionRatio!=1||law.volumetricShrinkage!=0);
}
// Store the isotropic source divided by the reference 3K. Assembly and
// stress output must use the same total stress and the same pore pressure.
__device__ inline void materialSource(Mesh m,int c,const SolidQ& q,const PhysicsConfig& p,
    const Real* volumes,double dT){
    const auto& law=p.constitutive;
    const bool usesComposition=law.charModulusRatio!=1||law.charExpansionRatio!=1||law.volumetricShrinkage!=0;
    const double x=usesComposition?conversion(law,q):0;
    const double ratio=m.stiffnessRatio?modulusRatio(law,x,dT):1.;
    const double strainV=volumetricEigenstrain(law,x,dT,p.meshMotion.volumetricExpansionCoefficient);
    double pressureTerm=0;
    if(law.biotCoefficient!=0&&q.porosity>0){
        // Use final inventory and conservative temperature on the material
        // mesh before elastic motion, never a previous nonlinear iterate.
        double gasR=0;
        for(int j=0;j<Ns;++j)gasR+=double(q.pore[j])*p.species[j].R;
        const double pressure=gasR*(dT+p.meshMotion.referenceTemperature)/(q.porosity*volumes[c]);
        pressureTerm=poreStress(law,pressure);
    }
    const double source=ratio*(strainV/3.)+pressureTerm/(3*m.lambda+2*m.mu);
    if(!(ratio>0)||!isfinite(ratio)||!isfinite(source)){
        fail(m.report,11);
        if(m.stiffnessRatio)m.stiffnessRatio[c]=1;
        m.isotropicSource[c]=0;
        return;
    }
    if(m.stiffnessRatio)m.stiffnessRatio[c]=ratio;
    m.isotropicSource[c]=source;
}
template<bool evolve>
__global__ void strain(Mesh m,const Step* step){
    int c=index();if(c>=m.nc)return;
    const Offset t=step->temperature[c];
    const double dT=step->shift+double(t.high)+double(t.low);
    if constexpr(evolve)materialSource(m,c,step->inventory[c],*step->physics,step->volumes,dT);
    else{
        m.isotropicSource[c]=step->alpha*dT;
        if(!isfinite(m.isotropicSource[c]))fail(m.report,4);
    }
}
__device__ inline V gasImpulse(const Step* step,int slot){
    return *reinterpret_cast<const V*>(step->impulse+slot*step->stride);
}
__global__ void load(Mesh m,System s,const Step* step){
    int i=index();if(i>=m.nr)return;
    V f=m.supportForce[i];
    if(step->impulse)for(int k=m.cornerStart[i];k<m.cornerStart[i+1];++k){
        Corner e=m.corners[k];int slot=m.faces[e.face].load;
        if(slot>=0)f+=gasImpulse(step,slot)*(step->inverseTime*m.weight[e.vertex]);
    }
    s.z[i]=f;V thermal{};
    for(int k=m.incStart[i];k<m.incStart[i+1];++k){
        int j=m.inc[k];thermal+=m.integral[j]*m.isotropicSource[m.cellAt[j]];
    }
    s.rhs[i]=m.project[i]*(f+thermal*(3*m.lambda+2*m.mu));
}
template<bool variable>
__global__ void assemble(Mesh m,System s){
    int i=index();if(i>=m.nr)return;
    const M pi=m.project[i];
    for(int k=m.rows[i];k<m.rows[i+1];++k){
        int j=m.columns[k];M raw{};
        for(int a=m.blockStart[k];a<m.blockStart[k+1];++a){
            const int e=m.terms[a],id=e<0?-1-e:e-1;
            M block=e<0?transpose(m.tensor[id]):m.tensor[id];
            // For fixed Poisson ratio the entire cell block scales with E.
            // Reuse the condensed element tensor even when E varies each step.
            if constexpr(variable)block=block*m.stiffnessRatio[m.pair[id].cell];
            raw=raw+block;
        }
        M b=pi*raw*m.project[j];
        if(i==j){
            // Positive diagonal completion on eliminated components.
            b=(b+transpose(b))*0.5+(diag(1)-pi)*(trace(raw)/3.);
            s.inverse[i]=inverse(b,m.report,5);
        }
        const double vals[]={b.a.x,b.a.y,b.a.z,b.b.x,b.b.y,b.b.z,b.c.x,b.c.y,b.c.z};
        #pragma unroll
        for(int t=0;t<9;++t)s.matrix[std::size_t(t)*m.nnz+k]=vals[t];
    }
    s.x[i]=pi*s.x[i];
}

__device__ inline V warpSum(V a){
    #pragma unroll
    for(int i=16;i;i/=2){
        a.x+=__shfl_down_sync(0xffffffff,a.x,i);
        a.y+=__shfl_down_sync(0xffffffff,a.y,i);
        a.z+=__shfl_down_sync(0xffffffff,a.z,i);
    }
    return a;
}
__device__ inline V reduce(V v){
    __shared__ double tmp[3][32];
    unsigned lane=threadIdx.x%32,w=threadIdx.x/32;
    v=warpSum(v);
    __syncthreads();
    if(!lane){tmp[0][w]=v.x;tmp[1][w]=v.y;tmp[2][w]=v.z;}
    __syncthreads();
    if(!w)v=warpSum(lane<blockDim.x/32?V{tmp[0][lane],tmp[1][lane],tmp[2][lane]}:V{});
    return v;
}
#include "mechanics/Rigid.cuh"
#include "mechanics/BlockPCG.cuh"



__global__ void initialState(Mesh m){
    int i=index();if(i>=m.nv)return;
    m.elasticU[i]=vector(m.endpoint[i])-m.reference[i];
}
__global__ void initialStrain(Mesh m,const SolidQ* solid,const PhysicsConfig* p,const Real* volumes){
    int c=index();if(c>=m.nc)return;
    MaterialTemperature temperature;
    if(!recoverSolid<false>(solid[c],*p,temperature,nullptr,c)){fail(m.report,4);return;}
    const auto& a=p->meshMotion;
    const double dT=(double(temperature.high)-a.referenceTemperature)+double(temperature.low);
    if(evolvesMechanically(p->constitutive))materialSource(m,c,solid[c],*p,volumes,dT);
    else m.isotropicSource[c]=a.volumetricExpansionCoefficient*dT/3;
}
__device__ inline V endpointPosition(Mesh m,System s,int i){
    return m.reference[i]+s.x[m.row[i]];
}
// Run before endpoints overwrites the accepted coordinates. Use the same
// face impulse and corner weights as load(). The force is the window mean,
// the normal is frozen with the gas stage. No tangential work or heat.
__global__ void normalLoadWork(Mesh m,System s,const Step* step,const int* faces,int count,Real* work){
    const int slot=index();if(slot>=count)return;
    const int f=faces[slot];
    const ugkp::gpu::geometry::TopologyView t{m.faceStart,m.facePoint};
    const auto old=ugkp::gpu::geometry::faceGeometry(f,t,m.endpoint);
    if(old.invalid){work[slot]=0;fail(m.report,1);return;}
    const V n=normalized(vector(old.area));
    V du{};
    for(int k=m.faceStart[f];k<m.faceStart[f+1];++k){
        const int i=m.facePoint[k];
        du+=(endpointPosition(m,s,i)-vector(m.endpoint[i]))*m.weight[k];
    }
    const V force=gasImpulse(step,slot)*step->inverseTime;
    work[slot]=dot(force,n)*dot(du,n);
    if(!isfinite(work[slot]))fail(m.report,12);
}
__global__ void endpoints(Mesh m,System s){
    int i=index();if(i>=m.nv)return;
    const V u=s.x[m.row[i]],x=endpointPosition(m,s,i);
    if(!finite(x))fail(m.report,10);
    m.elasticU[i]=u;m.endpoint[i]={x.x,x.y,x.z};
}
__global__ void stress(Mesh m){
    int c=index();if(c>=m.nc)return;
    Cell cell=m.cell[c];M g=cellGradient(m,c);
    const double ratio=m.stiffnessRatio?m.stiffnessRatio[c]:1.;
    M sigma=(g+transpose(g))*(ratio*m.mu)+diag((ratio*m.lambda)*trace(g)-(3*m.lambda+2*m.mu)*m.isotropicSource[c]);
    M d=sigma-diag(trace(sigma)/3);V u{};
    for(int k=cell.start;k<cell.end;++k)u+=m.elasticU[m.point[k]];
    const double vm=sqrt(1.5*(dot(d.a,d.a)+dot(d.b,d.b)+dot(d.c,d.c)));
    if(!isfinite(vm)||!finite(sigma.a)||!finite(sigma.b)||!finite(sigma.c))fail(m.report,10);
    m.fields[c]={u/double(cell.end-cell.start),{sigma.a.x,sigma.b.y,sigma.c.z},{sigma.a.y,sigma.b.z,sigma.c.x},vm};
}
inline void verify(MechanicalReport r){
    static const char* errors[]={"","degenerate boundary face","nonpositive reference tetrahedron",
        "invalid elastic deformation","invalid solid temperature","nonpositive stiffness diagonal",
        "degenerate rigid modes","unbalanced force or torque on a free rigid mode; specify solid supports",
        "nonpositive curvature or nonfinite residual","iteration limit reached","nonfinite displacement or stress",
        "invalid constitutive modulus, eigenstrain or pore pressure","nonfinite normal gas-load work"};
    if(r.failure)throw std::runtime_error(std::string("GPU solid mechanics: ")+errors[r.failure]+
        " (iterations="+std::to_string(r.iterations)+")");
}
} // namespace elastic
using namespace elastic;
void fitMechanicalBlocks(ugkp::gpu::WorkPlan& work){
    ugkp::gpu::fitWorkBlock("gpuSparseBlockThreads",work.sparseBlockThreads,initialStrain);
}
struct SolidMechanics::Implementation {
    CudaFault fault;
    DeviceStream initial;
    cudaStream_t stream=nullptr;
    ugkp::gpu::PinnedTransferQueue transfer;
    std::vector<std::shared_ptr<void>> arrays;
    Buffer<Point> recession;
    Mesh m{};System s{};
    int entries=0,threads=128;
    Step* step=nullptr;
    int workCount=0;
    int* workFaces=nullptr;
    Real* faceWork=nullptr;
    cudaGraphExec_t exec[2]{};
    MechanicalReport report{};
    std::vector<Vec3> output,reference;
    bool geometryReady=false,active=false,prepared=false,evolving=false;
    std::uint64_t topology=0;
    ~Implementation(){transfer.drain();for(auto e:exec)if(e)cudaGraphExecDestroy(e);}
    template<class T> T* allocate(std::size_t n){
        if(!n)return nullptr;
        auto owner=std::make_shared<Buffer<T>>();
        if(!owner->resize(n,fault))throw std::runtime_error(fault.message);
        arrays.push_back(owner);return owner->data();
    }
    template<class T> T* upload(const std::vector<T>& v){
        T* dst=allocate<T>(v.size());transfer.upload(dst,v.data(),v.size()*sizeof(T));return dst;
    }
    void bind(void* raw){
        if(!raw&&!initial.get()&&!initial.create(fault))throw std::runtime_error(fault.message);
        stream=raw?static_cast<cudaStream_t>(raw):initial.get();transfer.bind(stream);
    }
    int blocks(int n)const{return 1+(n-1)/threads;}
    void prepare(const HostMesh& mesh,const std::vector<Vec3>& x,const SolidMechanicsOptions& o,const std::vector<int>& loaded,const PhysicsConfig& physics){
        if(prepared)return;
        if(x.empty()||x.size()!=mesh.points.size()||mesh.volumes.empty()||!(o.youngModulus>0))
            throw std::runtime_error("invalid GPU solid mechanics input");
        auto graph=build(mesh,o,loaded);
        topology=mesh.topologyHash;
        const int plan=ugkp::gpu::workPlan().sparseBlockThreads;
        threads=std::max(32,(plan/32)*32);
        m.nv=x.size();m.nc=graph.cells.size();m.nf=graph.faces.size();m.nt=graph.tets.size();
        m.np=graph.pairs.size();m.nr=graph.representative.size();m.nnz=graph.columns.size();
        m.nb=graph.bodies.size();m.axis=graph.emptyAxis;entries=graph.points.size();
        m.hasSymmetry=std::any_of(o.boundaries.begin(),o.boundaries.end(),
            [](const MechanicalBoundary& bc){return bc.geometricSymmetry;});
        m.cell=upload(graph.cells);m.tet=upload(graph.tets);m.pair=upload(graph.pairs);m.role=upload(graph.role);
        m.point=upload(graph.points);m.cellAt=upload(graph.cellAt);
        m.faceStart=upload(mesh.faceOffsets);m.facePoint=upload(mesh.facePoints);
        m.row=upload(graph.row);m.rep=upload(graph.representative);m.cornerStart=upload(graph.cornerOffsets);
        m.incStart=upload(graph.incidenceOffsets);m.inc=upload(graph.incidence);
        m.rows=upload(graph.rows);m.columns=upload(graph.columns);m.blockStart=upload(graph.blockOffsets);
        m.terms=upload(graph.terms);m.members=upload(graph.members);m.body=upload(graph.bodies);
        m.mode=allocate<Mode>(m.nb);m.corners=upload(graph.corners);m.faces=upload(graph.faces);m.bc=upload(o.boundaries);
        m.reference=upload(x);m.center=allocate<V>(m.nc);m.centerF=allocate<V>(m.nf);m.area=allocate<V>(m.nf);
        m.integral=allocate<V>(entries);m.elasticU=allocate<V>(m.nv);m.supportForce=allocate<V>(m.nr);
        m.endpoint=allocate<Point>(m.nv);
        transfer.upload(m.endpoint,mesh.points.data(),m.nv*sizeof(Point));
        m.volume=allocate<double>(m.nc);m.weight=allocate<double>(mesh.facePoints.size());m.isotropicSource=allocate<double>(m.nc);
        const auto& motion=physics.meshMotion;
        if(motion.elastic&&motion.gasLoads&&motion.policy==MeshMotionPolicy::ThermalExpansion&&!loaded.empty()){
            workCount=int(loaded.size());
            workFaces=upload(loaded);
            faceWork=allocate<Real>(workCount);
        }
        const auto& law=physics.constitutive;
        evolving=evolvesMechanically(law);
        if(evolving&&law.variableStiffness())m.stiffnessRatio=allocate<double>(m.nc);
        m.project=allocate<M>(m.nr);m.tensor=allocate<M>(m.np);m.pullback=allocate<M>(m.nc);
        m.shape=allocate<Shape>(m.nt);m.fields=allocate<MechanicalField>(m.nc);
        m.mu=o.youngModulus/(2*(1+o.poissonRatio));m.lambda=2*m.mu*o.poissonRatio/(1-2*o.poissonRatio);
        step=allocate<Step>(1);
        m.report=allocate<MechanicalReport>(1);s.report=m.report;
        s.n=m.nr;s.nnz=m.nnz;s.rows=m.rows;s.columns=m.columns;s.partCount=1+(m.nr-1)/(threads/32);
        s.limit=std::max(1024,3*m.nr);
        s.matrix=allocate<double>(std::size_t(m.nnz)*9);s.inverse=allocate<M>(s.n);
        s.x=allocate<V>(s.n);s.rhs=allocate<V>(s.n);s.r=allocate<V>(s.n);
        s.p=allocate<V>(s.n);s.z=allocate<V>(s.n);s.ap=allocate<V>(s.n);
        s.parts=allocate<V>(s.partCount);s.ctl=allocate<Control>(1);
        checked(cudaMemsetAsync(s.x,0,s.n*sizeof(V),stream));
        initialState<<<blocks(m.nv),threads,0,stream>>>(m);
        prepared=true;
    }

    void rebuild(){
        faces<<<blocks(m.nf),threads,0,stream>>>(m);
        centers<<<blocks(m.nc),threads,0,stream>>>(m);
        shapes<<<blocks(m.nt),threads,0,stream>>>(m);
        gradients<<<blocks(entries),threads,0,stream>>>(m,entries);
        tensors<<<blocks(m.np),threads,0,stream>>>(m);
        supports<<<blocks(m.nr),threads,0,stream>>>(m);
        if(m.nb)rigidBasis<<<m.nb,128,0,stream>>>(m);
        if(!m.stiffnessRatio)assemble<false><<<blocks(m.nr),threads,0,stream>>>(m,s);
        checked(cudaGetLastError());geometryReady=true;
    }
    void geometry(bool moved){
        if(!geometryReady)rebuild();
        if(moved){
            pullback<<<blocks(m.nc),threads,0,stream>>>(m);
            shiftReference<<<blocks(m.nr),threads,0,stream>>>(m,s.z,recession.data());
            applyReference<<<blocks(m.nv),threads,0,stream>>>(m,s.z);
            rebuild();
        }
    }
    void solve(const Step& input,bool moved){
        checked(cudaMemsetAsync(m.report,0,sizeof(MechanicalReport),stream));
        if(!geometryReady)geometry(false);
        if(moved&&recession.size()!=std::size_t(m.nv))throw std::runtime_error("missing GPU recession endpoint");
        // Stable buffer addresses permit just two graph executables. Their small
        // descriptor follows material buffer rebinding and variable window duration.
        transfer.upload(step,&input,sizeof(input));
        auto& graph=exec[moved];
        if(!graph)graph=makeSolver(s,stream,threads,[&]{
            geometry(moved);
            if(evolving)strain<true><<<blocks(m.nc),threads,0,stream>>>(m,step);
            else strain<false><<<blocks(m.nc),threads,0,stream>>>(m,step);
            if(m.stiffnessRatio)assemble<true><<<blocks(m.nr),threads,0,stream>>>(m,s);
            load<<<blocks(m.nr),threads,0,stream>>>(m,s,step);
            if(m.nb)rigidProjection<false><<<m.nb,128,0,stream>>>(m,s);
        },[&]{
            if(workCount)normalLoadWork<<<blocks(workCount),threads,0,stream>>>(m,s,step,workFaces,workCount,faceWork);
            endpoints<<<blocks(m.nv),threads,0,stream>>>(m,s);
            if(m.nb)rigidProjection<true><<<m.nb,128,0,stream>>>(m,s);
            stress<<<blocks(m.nc),threads,0,stream>>>(m);
        });
        checked(cudaGraphLaunch(graph,stream));
        // The existing host ALE certification consumes coordinates, never K, x,
        // force, temperature or stress arrays. The gas solver borrows m.endpoint.
        static_assert(sizeof(V)==sizeof(Point)&&offsetof(V,z)==offsetof(Point,z));
        output.resize(m.nv);
        transfer.download(output.data(),m.endpoint,m.nv*sizeof(V));
        if(moved){
            reference.resize(m.nv);
            transfer.download(reference.data(),m.reference,m.nv*sizeof(V));
        }
        transfer.download(&report,m.report,sizeof(report));active=true;
    }
};
SolidMechanics::SolidMechanics()=default;
SolidMechanics::~SolidMechanics()=default;
ugkp::gpu::geometry::Point* SolidMechanics::recessionEndpoint(std::size_t points){
    if(!data_)data_=std::make_unique<Implementation>();
    auto& d=*data_;
    if(!d.recession.size()&&!d.recession.resize(points,d.fault))throw std::runtime_error(d.fault.message);
    if(d.recession.size()!=points)throw std::runtime_error("invalid recession point count");
    return d.recession.data();
}
void SolidMechanics::enqueue(const HostState& base,bool receded,
    const ModelConfig& model,MechanicalInput window,Real dt,std::vector<SolidQ>* inventory){
    if(!data_)data_=std::make_unique<Implementation>();
    auto& d=*data_;d.bind(window.stream);
    d.prepare(base.solidMesh,base.solidMesh.referencePoints,model.solidMechanics,base.surface.solidFace,model.physics);
    const auto& motion=model.physics.meshMotion;
    if(window.cells!=std::size_t(d.m.nc)||!window.offsets||(inventory&&!window.inventory)||d.topology!=base.solidMesh.topologyHash||
        (d.evolving&&(!window.inventory||!window.volumes||!window.physics))||
        (motion.gasLoads&&(window.faces!=base.surface.solidFace.size()||(!window.impulse&&window.faces))))
        throw std::runtime_error("mechanical material-window topology mismatch");
    d.solve({static_cast<const Offset*>(window.offsets),
        motion.gasLoads?static_cast<const unsigned char*>(window.impulse):nullptr,window.stride,
        window.origin-motion.referenceTemperature,motion.volumetricExpansionCoefficient/3,1/dt,
        window.inventory,window.volumes,window.physics},receded);
    if(inventory){
        inventory->resize(window.cells);
        d.transfer.download(inventory->data(),window.inventory,window.cells*sizeof(SolidQ));
    }
}
bool SolidMechanics::collect(std::vector<Vec3>& endpoint,std::vector<Vec3>* reference,MechanicalReport& report,
    std::string& error,std::vector<Real>* normalWork){
    try{
        auto& d=*data_;
        if(normalWork){
            normalWork->resize(d.workCount);
            if(d.workCount)d.transfer.download(normalWork->data(),d.faceWork,d.workCount*sizeof(Real));
        }
        d.transfer.finish();report=d.report;verify(report);
        endpoint.swap(d.output);if(reference)reference->swap(d.reference);
        return true;
    }catch(const std::exception& e){error=e.what();return false;}
}
const ugkp::gpu::geometry::Point* SolidMechanics::residentEndpoint()const{return data_->m.endpoint;}
void SolidMechanics::snapshot(const HostState& state,const ModelConfig& model,std::vector<MechanicalField>& fields){
    if(!data_)data_=std::make_unique<Implementation>();
    auto& d=*data_;
    Buffer<PhysicsConfig> config;
    Buffer<SolidQ> initialSolid;
    Buffer<Real> initialVolumes;
    if(!d.active){
        d.bind(nullptr);
        d.prepare(state.solidMesh,state.solidMesh.referencePoints,model.solidMechanics,state.surface.solidFace,model.physics);
        checked(cudaMemsetAsync(d.m.report,0,sizeof(MechanicalReport),d.stream));
        d.geometry(false);
        auto p=model.physics;p.diagnostics=nullptr;p.tolerances.diagnostics=nullptr;
        if(!config.resize(1,d.fault)||!initialSolid.resize(state.solid.size(),d.fault))
            throw std::runtime_error(d.fault.message);
        d.transfer.upload(config.data(),&p,sizeof(p));
        d.transfer.upload(initialSolid.data(),state.solid.data(),state.solid.size()*sizeof(SolidQ));
        if(d.evolving&&p.constitutive.biotCoefficient!=0){
            if(!initialVolumes.resize(state.solidMesh.volumes.size(),d.fault))
                throw std::runtime_error(d.fault.message);
            d.transfer.upload(initialVolumes.data(),state.solidMesh.volumes.data(),state.solidMesh.volumes.size()*sizeof(Real));
        }
        initialStrain<<<d.blocks(d.m.nc),d.threads,0,d.stream>>>(d.m,initialSolid.data(),config.data(),initialVolumes.data());
        stress<<<d.blocks(d.m.nc),d.threads,0,d.stream>>>(d.m);
        d.transfer.download(&d.report,d.m.report,sizeof(d.report));d.active=true;
    }
    fields.resize(d.m.nc);d.transfer.download(fields.data(),d.m.fields,fields.size()*sizeof(MechanicalField));
    d.transfer.finish();verify(d.report);
}

} // namespace chmt

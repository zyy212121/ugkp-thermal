#ifndef UGKP_RADIATION_FGMRES_CUH
#define UGKP_RADIATION_FGMRES_CUH
#include "ExecutionGraph.cuh"
#include "CompensatedArithmetic.H"
#include <functional>
#include <algorithm>
#include <cmath>
namespace ugkp { namespace gpu {
namespace radiationFgmresDetail {
using R=RadiationReal;
constexpr int restart=16;
__device__ R propagatingMax(R a,R b){return isnan(a)?a:isnan(b)?b:fmax(a,b);}
struct Controls { R tolerance=R(1e-6),relativeTolerance=R(0),small=R(1e-30);int maximumIterations=200; const unsigned long long* availableWork=nullptr;const bool* correctPublishedResidual=nullptr; };
enum class StopReason {NotStarted=0,Converged=1,IterationLimit=2,Breakdown=3,NonFinite=4,Stagnation=5,WorkLimit=6};
struct Report {int iterations=0,residualChecks=0;R initialResidual=0,finalResidual=0,relativeResidual=0;StopReason stopReason=StopReason::NotStarted;bool converged=false;int breakdowns=0;bool nonFinite=false;unsigned long long negativeIntensityBits=0;};
struct State {R beta,initialNorm,target;int used,active,changed;unsigned long long workLimit;Report report;};
template<bool Maximum>
__device__ inline R joinReduction(R a,R b){
 if constexpr(Maximum)return propagatingMax(a,b);
 else return a+b;
}

// Keep the existing upper-half/lower-half pairings. Once one warp owns
// the remainder of the tree its lanes can exchange registers directly.
template<bool Maximum>
__device__ inline R blockReduction(R value,R* shared){
 const int lane=threadIdx.x;
 shared[lane]=value;
 __syncthreads();
 for(int offset=blockDim.x/2;offset>=warpSize;offset/=2){
     if(lane<offset)shared[lane]=joinReduction<Maximum>(shared[lane],shared[lane+offset]);
     __syncthreads();
 }
 if(lane<warpSize){
     value=shared[lane];
     const unsigned mask=__activemask();
     for(int offset=min(int(blockDim.x),warpSize)/2;offset>0;offset/=2){
         const R right=__shfl_down_sync(mask,value,offset);
         if(lane<offset)value=joinReduction<Maximum>(value,right);
     }
     if(!lane)shared[0]=value;
 }
 __syncthreads();
 return shared[0];
}
__device__ inline R sum(R value,R* shared){return blockReduction<false>(value,shared);}
__device__ inline R maximum(R value,R* shared){return blockReduction<true>(value,shared);}
__device__ inline bool affordable(const State& state){
 return 3ULL*state.report.iterations+state.report.residualChecks+4<=state.workLimit;
}
__device__ inline bool canIterate(const State& state,Controls controls){
 return state.report.iterations<controls.maximumIterations&&affordable(state);
}
__device__ bool reachedTarget(R maxr,R norm,R den,const State& state,Controls c,bool first){
 if(first&&c.correctPublishedResidual&&*c.correctPublishedResidual&&norm>0)return false;
 return maxr<=c.tolerance*propagatingMax(den,c.small)||(c.relativeTolerance>0&&norm<=c.relativeTolerance*state.initialNorm);
}
__device__ void reportResidual(State* s,R maxr,R norm,R den,bool done,Controls c){
 ++s->report.residualChecks;
 s->report.nonFinite=s->report.nonFinite||!isfinite(maxr)||!isfinite(norm)||!isfinite(den)||!isfinite(s->report.finalResidual);
 s->report.relativeResidual=s->initialNorm>R(0)?norm/s->initialNorm:(norm==R(0)?R(0):R(INFINITY));
 s->report.converged=done&&!s->report.nonFinite;
 s->report.stopReason=s->report.converged?StopReason::Converged:s->report.nonFinite?StopReason::NonFinite:
     s->report.iterations>=c.maximumIterations?(s->report.breakdowns?StopReason::Breakdown:StopReason::IterationLimit):
     !affordable(*s)?StopReason::WorkLimit:s->report.iterations>0&&!s->changed?StopReason::Stagnation:StopReason::NotStarted;
}
__global__ void initialize(State* s,Controls controls){
 if(!threadIdx.x){*s={};s->workLimit=controls.availableWork?*controls.availableWork:~0ULL;}
}
__global__ void residual(int n,const R* rowScale,const R* defect,R* v,State* s,Controls c,bool first,cudaGraphConditionalHandle loop){
 extern __shared__ R tmp[];R ss=0,m=0,scale=0;
 for(int i=threadIdx.x;i<n;i+=blockDim.x){R r=defect[i];v[i]=r;m=propagatingMax(m,fabs(r));scale=propagatingMax(scale,rowScale[i]);}
 R maxr=maximum(m,tmp);__syncthreads();
 for(int i=threadIdx.x;i<n;i+=blockDim.x){R q=maxr>0?v[i]/maxr:R(0);ss+=q*q;}
 R norm=maxr*sqrt(sum(ss,tmp));__syncthreads();R den=maximum(scale,tmp);__syncthreads();
 if(!threadIdx.x){s->beta=norm;s->report.finalResidual=maxr/propagatingMax(den,c.small);
 if(first){s->initialNorm=norm;s->report.initialResidual=s->report.finalResidual;}
 s->target=propagatingMax(c.tolerance*propagatingMax(den,c.small),c.relativeTolerance*s->initialNorm);
 bool done=reachedTarget(maxr,norm,den,*s,c,first);
 reportResidual(s,maxr,norm,den,done,c);
  s->active=!done&&!s->report.nonFinite&&(first||s->changed)&&canIterate(*s,c);
 s->used=0;if(!first)cudaGraphSetConditional(loop,s->active);}
}
__global__ void begin(int n,R* v,R* h,R* g,R* cs,R* sn,State* s){
 for(int i=threadIdx.x;i<n;i+=blockDim.x)v[i]=s->beta>0?v[i]/s->beta:R(0);
 for(int i=threadIdx.x;i<(restart+1)*restart;i+=blockDim.x)h[i]=0;
 for(int i=threadIdx.x;i<=restart;i+=blockDim.x)g[i]=i?R(0):s->beta;
 for(int i=threadIdx.x;i<restart;i+=blockDim.x){cs[i]=0;sn[i]=0;}
}
__global__ void gate(State* s,Controls c,cudaGraphConditionalHandle handle){if(!threadIdx.x)cudaGraphSetConditional(handle,s->active&&canIterate(*s,c));}
__global__ void arnoldi(int n,int j,R* v,R* w,R* h,R* g,R* cs,R* sn,State* s,Controls c){
 extern __shared__ R tmp[];
 for(int pass=0;pass<2;++pass)for(int k=0;k<=j;++k){
 R local=0;for(int i=threadIdx.x;i<n;i+=blockDim.x)local+=v[k*n+i]*w[i];
 R dot=sum(local,tmp);__syncthreads();if(!threadIdx.x)h[j*(restart+1)+k]+=dot;
 for(int i=threadIdx.x;i<n;i+=blockDim.x)w[i]-=dot*v[k*n+i];__syncthreads();}
 R local=0;for(int i=threadIdx.x;i<n;i+=blockDim.x)local=propagatingMax(local,fabs(w[i]));
 R magnitude=maximum(local,tmp);__syncthreads();local=0;
 for(int i=threadIdx.x;i<n;i+=blockDim.x){R q=magnitude>0?w[i]/magnitude:R(0);local+=q*q;}
 R norm=magnitude*sqrt(sum(local,tmp));__syncthreads();
 for(int i=threadIdx.x;i<n;i+=blockDim.x)v[(j+1)*n+i]=norm>0?w[i]/norm:R(0);
 if(!threadIdx.x){R* col=h+j*(restart+1);col[j+1]=norm;
 for(int k=0;k<j;++k){R a=col[k],b=col[k+1];col[k]=cs[k]*a+sn[k]*b;col[k+1]=-sn[k]*a+cs[k]*b;}
 R a=col[j],b=col[j+1],r=hypot(a,b);cs[j]=r>0?a/r:R(1);sn[j]=r>0?b/r:R(0);col[j]=r;col[j+1]=0;
 R gj=g[j];g[j]=cs[j]*gj;g[j+1]=-sn[j]*gj;s->used=j+1;++s->report.iterations;
 if(!isfinite(r)||!isfinite(norm)||!isfinite(g[j+1]))s->report.nonFinite=true;
 if(!(r>0)||!(norm>0))++s->report.breakdowns;
 s->active=isfinite(r)&&r>0&&norm>0&&fabs(g[j+1])>s->target&&canIterate(*s,c);}
}
__device__ void updateFeasibleIntensity(int n,CompensatedField<R> x,const R* z,const R* weights,State* state){
 const int first=blockIdx.x*blockDim.x+threadIdx.x;
 const int stride=gridDim.x*blockDim.x;
 bool changed=false;
 R maximumCorrection=0;
 for(int i=first;i<n;i+=stride){
     const auto previous=x.get(i);
     auto value=previous;
     for(int k=0;k<state->used;++k)value.addProduct(z[k*n+i],weights[k]);
     if(isfinite(value.high)&&value.less({0,0})){
         maximumCorrection=fmax(maximumCorrection,-value.high);
         value={};
     }
     changed|=value.high!=previous.high||value.low!=previous.low;
     x.set(i,value);
 }
 if(maximumCorrection>0)
     atomicMax(&state->report.negativeIntensityBits,
         static_cast<unsigned long long>(__double_as_longlong(double(maximumCorrection))));
 const int anyChanged=__syncthreads_or(changed);
 if(!threadIdx.x&&anyChanged)atomicExch(&state->changed,1);
}
__global__ void update(int n,CompensatedField<R> x,const R* z,const R* h,R* g,State* s){
 if(!threadIdx.x){s->changed=0;for(int k=s->used-1;k>=0;--k){R q=g[k];for(int j=k+1;j<s->used;++j)q-=h[j*(restart+1)+k]*g[j];R d=h[k*(restart+1)+k];g[k]=d!=0?q/d:R(0);}}
 __syncthreads();
 updateFeasibleIntensity(n,x,z,g,s);
}
__global__ void parallelDots(int n,int j,const R* v,const R* w,R* partial){
 extern __shared__ R tmp[];int k=blockIdx.y;R q=0;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)q+=v[k*n+i]*w[i];
 q=sum(q,tmp);if(!threadIdx.x)partial[k*gridDim.x+blockIdx.x]=q;
}
__global__ void finishDots(int blocks,int j,const R* partial,R* dots,R* h){
 extern __shared__ R tmp[];int k=blockIdx.x;R q=0;
 for(int i=threadIdx.x;i<blocks;i+=blockDim.x)q+=partial[k*blocks+i];q=sum(q,tmp);
 if(!threadIdx.x){dots[k]=q;h[j*(restart+1)+k]+=q;}
}
__global__ void subtractDots(int n,int j,const R* v,R* w,const R* dots){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){R q=w[i];for(int k=0;k<=j;++k)q-=dots[k]*v[k*n+i];w[i]=q;}
}
// The second orthogonalization pass already owns each updated vector entry.
// Collect its block norm before reading the vector back from global memory.
template<bool Residual>
__global__ void vectorStats(int n,const R* rowScale,const R* values,R* output,R* partial,
    const R* basis=nullptr,const R* dots=nullptr,int column=-1){
 extern __shared__ R tmp[];
 R localMax=0,localDen=0,localSum=0;
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
     R value=values[i];
     if constexpr(!Residual)
         for(int k=0;k<=column;++k)value-=dots[k]*basis[k*n+i];
     output[i]=value;
     localMax=propagatingMax(localMax,fabs(value));
     if constexpr(Residual)localDen=propagatingMax(localDen,rowScale[i]);
 }
 const R blockMax=maximum(localMax,tmp);__syncthreads();
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){
     const R scaled=blockMax>0?output[i]/blockMax:R(0);
     localSum+=scaled*scaled;
 }
 const R blockSum=sum(localSum,tmp);
 if(!threadIdx.x){partial[blockIdx.x]=blockMax;partial[gridDim.x+blockIdx.x]=blockSum;}
 if constexpr(Residual){
     __syncthreads();
     const R den=maximum(localDen,tmp);
     if(!threadIdx.x)partial[2*gridDim.x+blockIdx.x]=den;
 }
}

template<bool Residual>
__device__ void completeVectorStats(int blocks,const R* partial,R* tmp,R& maxr,R& norm,R& den){
 R localMax=0,localDen=0,localSum=0;
 for(int i=threadIdx.x;i<blocks;i+=blockDim.x){
     localMax=propagatingMax(localMax,partial[i]);
     if constexpr(Residual)localDen=propagatingMax(localDen,partial[2*blocks+i]);
 }
 maxr=maximum(localMax,tmp);__syncthreads();
 for(int i=threadIdx.x;i<blocks;i+=blockDim.x){
     const R scaled=maxr>0?partial[i]/maxr:R(0);
     localSum+=scaled*scaled*partial[blocks+i];
 }
 norm=maxr*sqrt(sum(localSum,tmp));
 if constexpr(Residual){__syncthreads();den=maximum(localDen,tmp);}
}

__global__ void finishResidual(int blocks,const R* partial,State* s,Controls c,bool first,cudaGraphConditionalHandle loop){
 extern __shared__ R tmp[];
 R maxr,norm,den;
 completeVectorStats<true>(blocks,partial,tmp,maxr,norm,den);
 if(threadIdx.x)return;
 s->beta=norm;
 s->report.finalResidual=maxr/propagatingMax(den,c.small);
 if(first){s->initialNorm=norm;s->report.initialResidual=s->report.finalResidual;}
 s->target=propagatingMax(c.tolerance*propagatingMax(den,c.small),c.relativeTolerance*s->initialNorm);
 bool done=reachedTarget(maxr,norm,den,*s,c,first);
 reportResidual(s,maxr,norm,den,done,c);
 s->active=!done&&!s->report.nonFinite&&(first||s->changed)&&canIterate(*s,c);s->used=0;if(!first)cudaGraphSetConditional(loop,s->active);
}
__global__ void parallelBegin(int n,R* v,R* h,R* g,R* cs,R* sn,State* s){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)v[i]=s->beta>0?v[i]/s->beta:R(0);
 if(blockIdx.x==0){for(int i=threadIdx.x;i<17*16;i+=blockDim.x)h[i]=0;
 for(int i=threadIdx.x;i<=16;i+=blockDim.x)g[i]=i?R(0):s->beta;
 for(int i=threadIdx.x;i<16;i+=blockDim.x){cs[i]=0;sn[i]=0;}}
}
__global__ void finishArnoldi(int j,int blocks,const R* partial,R* nextNorm,R* h,R* g,R* cs,R* sn,State* s,Controls c){
 extern __shared__ R tmp[];
 R maxr,norm,den;
 completeVectorStats<false>(blocks,partial,tmp,maxr,norm,den);
 if(threadIdx.x)return;
 *nextNorm=norm;R* col=h+j*17;col[j+1]=norm;
 for(int k=0;k<j;++k){R a=col[k],b=col[k+1];col[k]=cs[k]*a+sn[k]*b;col[k+1]=-sn[k]*a+cs[k]*b;}
 R a=col[j],b=col[j+1],r=hypot(a,b);cs[j]=r>0?a/r:R(1);sn[j]=r>0?b/r:R(0);col[j]=r;col[j+1]=0;
 R gj=g[j];g[j]=cs[j]*gj;g[j+1]=-sn[j]*gj;s->used=j+1;++s->report.iterations;
 if(!isfinite(r)||!isfinite(norm)||!isfinite(g[j+1]))s->report.nonFinite=true;
 if(!(r>0)||!(norm>0))++s->report.breakdowns;
 s->active=isfinite(r)&&r>0&&norm>0&&fabs(g[j+1])>s->target&&canIterate(*s,c);
}
__global__ void normalizeVector(int n,const R* w,R* v,const R* nextNorm){
 for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x)v[i]=*nextNorm>0?w[i]/(*nextNorm):R(0);
}
__global__ void triangular(const R* h,R* g,State* s){
 if(threadIdx.x)return;s->changed=0;for(int k=s->used-1;k>=0;--k){R q=g[k];for(int j=k+1;j<s->used;++j)q-=h[j*17+k]*g[j];R d=h[k*17+k];g[k]=d!=0?q/d:R(0);}
}
__global__ void parallelUpdate(int n,CompensatedField<R> x,const R* z,const R* g,State* s){
 updateFeasibleIntensity(n,x,z,g,s);
}

}
class RadiationFgmres {
 using R=RadiationReal;using State=radiationFgmresDetail::State;
 int n_=0,blocks_=0;R *partial_=nullptr,*dots_=nullptr,*nextNorm_=nullptr;R *v_=nullptr,*z_=nullptr,*w_=nullptr,*h_=nullptr,*g_=nullptr,*cs_=nullptr,*sn_=nullptr;State* state_=nullptr;
 template<class T> static void allocate(T*& p,size_t n){executionGraphDetail::checked(cudaMalloc(reinterpret_cast<void**>(&p),(n?n:1)*sizeof(T)));}
 void release(){for(R* p:{v_,z_,w_,h_,g_,cs_,sn_,partial_,dots_,nextNorm_})if(p)cudaFree(p);if(state_)cudaFree(state_);v_=z_=w_=h_=g_=cs_=sn_=nullptr;state_=nullptr;partial_=dots_=nextNorm_=nullptr;n_=0;}
 public:
 using Controls=radiationFgmresDetail::Controls;using Report=radiationFgmresDetail::Report;
 using Operation=std::function<ExecutionGraphNode(ExecutionGraph,ExecutionGraphNode,const R*,R*)>;
 using ResidualOperation=std::function<ExecutionGraphNode(ExecutionGraph,ExecutionGraphNode,CompensatedField<R>,R*,R*)>;
 RadiationFgmres()=default;~RadiationFgmres(){release();}
 RadiationFgmres(const RadiationFgmres&)=delete;RadiationFgmres& operator=(const RadiationFgmres&)=delete;
 void configure(int n){if(n==n_&&state_)return;release();n_=n;allocate(v_,size_t(n)*17);allocate(z_,size_t(n)*16);allocate(w_,n);allocate(h_,17*16);allocate(g_,17);allocate(cs_,16);allocate(sn_,16);allocate(state_,1);blocks_=std::min(256,(n+127)/128);allocate(partial_,size_t(blocks_)*16);allocate(dots_,16);allocate(nextNorm_,1);}
 const Report* report()const{return &state_->report;}
 radiationFgmresDetail::State* state(){return state_;}
 private:
 void norm(R* rowScale,Controls controls,bool first,cudaGraphConditionalHandle handle,cudaStream_t st){
     using namespace radiationFgmresDetail;
     if(n_<512){residual<<<1,128,128*sizeof(R),st>>>(n_,rowScale,w_,v_,state_,controls,first,handle);return;}
     vectorStats<true><<<blocks_,128,128*sizeof(R),st>>>(n_,rowScale,w_,v_,partial_);
     finishResidual<<<1,128,128*sizeof(R),st>>>(blocks_,partial_,state_,controls,first,handle);
 }
 public:
 ExecutionGraphNode appendInitialResidual(ExecutionGraph graph,ExecutionGraphNode dep,void* stream,
     CompensatedField<R> x,R* rowScale,Controls controls,const ResidualOperation& measure){
     using namespace executionGraphDetail;
     auto st=static_cast<cudaStream_t>(stream);
     auto node=appendRecorded(graph,dep?std::vector<cudaGraphNode_t>{dep}:std::vector<cudaGraphNode_t>{},st,[&]{
         radiationFgmresDetail::initialize<<<1,1,0,st>>>(state_,controls);
     });
     node=measure(graph,node,x,w_,rowScale);
     return appendRecorded(graph,{node},st,[&]{norm(rowScale,controls,true,cudaGraphConditionalHandle{},st);});
 }
 ExecutionGraphNode appendIterations(ExecutionGraph graph,ExecutionGraphNode dep,void* stream,CompensatedField<R> x,R* rowScale,Controls controls,const Operation& apply,const Operation& precondition,const ResidualOperation& measure){
 using namespace radiationFgmresDetail;using namespace executionGraphDetail;auto st=static_cast<cudaStream_t>(stream);
 auto capture=[&](ExecutionGraph gr,ExecutionGraphNode d,auto fn){return appendCaptured(gr,d?std::vector<cudaGraphNode_t>{d}:std::vector<cudaGraphNode_t>{},st,fn);};
 cudaGraphConditionalHandle loop;checked(cudaGraphConditionalHandleCreate(&loop,graph,0,cudaGraphCondAssignDefault));
 auto node=capture(graph,dep,[&]{gate<<<1,1,0,st>>>(state_,controls,loop);});
 cudaGraph_t body=nullptr;auto finished=addWhile(graph,loop,{node},body);
 auto inner=capture(body,nullptr,[&]{if(n_<512)begin<<<1,128,0,st>>>(n_,v_,h_,g_,cs_,sn_,state_);else parallelBegin<<<blocks_,128,0,st>>>(n_,v_,h_,g_,cs_,sn_,state_);});
 for(int j=0;j<16;++j){
 cudaGraphConditionalHandle active;checked(cudaGraphConditionalHandleCreate(&active,body,0,cudaGraphCondAssignDefault));
 inner=capture(body,inner,[&]{gate<<<1,1,0,st>>>(state_,controls,active);});
 cudaGraph_t step=nullptr;auto conditional=addIf(body,active,{inner},step);
 auto work=precondition(step,nullptr,v_+size_t(j)*n_,z_+size_t(j)*n_);
 work=apply(step,work,z_+size_t(j)*n_,w_);
 capture(step,work,[&]{if(n_<512)arnoldi<<<1,128,128*sizeof(R),st>>>(n_,j,v_,w_,h_,g_,cs_,sn_,state_,controls);
 else{
 for(int pass=0;pass<2;++pass){
 parallelDots<<<dim3(blocks_,j+1),128,128*sizeof(R),st>>>(n_,j,v_,w_,partial_);
 finishDots<<<j+1,128,128*sizeof(R),st>>>(blocks_,j,partial_,dots_,h_);
 if(pass==0)subtractDots<<<blocks_,128,0,st>>>(n_,j,v_,w_,dots_);
 else vectorStats<false><<<blocks_,128,128*sizeof(R),st>>>(n_,nullptr,w_,w_,partial_,v_,dots_,j);
 }
 finishArnoldi<<<1,128,128*sizeof(R),st>>>(j,blocks_,partial_,nextNorm_,h_,g_,cs_,sn_,state_,controls);
 normalizeVector<<<blocks_,128,0,st>>>(n_,w_,v_+size_t(j+1)*n_,nextNorm_);
 }});
 inner=conditional;
 }
 inner=capture(body,inner,[&]{if(n_<512)update<<<1,128,0,st>>>(n_,x,z_,h_,g_,state_);else{triangular<<<1,1,0,st>>>(h_,g_,state_);parallelUpdate<<<blocks_,128,0,st>>>(n_,x,z_,g_,state_);}});
 inner=measure(body,inner,x,w_,rowScale);
 capture(body,inner,[&]{norm(rowScale,controls,false,loop,st);});
 return finished;
 }
};
}}
#endif

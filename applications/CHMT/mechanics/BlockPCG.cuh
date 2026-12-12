// A warp owns a BSR row. Adjacent lanes read adjacent blocks of each
// coefficient plane. Products and reductions never cross the device boundary.
__device__ inline V product(System s,int row,const V* x){
    V y{};
    for(int k=s.rows[row]+threadIdx.x%32;k<s.rows[row+1];k+=32){
        const auto v=x[s.columns[k]];
        double a[9];
        #pragma unroll
        for(int j=0;j<9;++j)a[j]=s.matrix[std::size_t(j)*s.nnz+k];
        y.x+=a[0]*v.x+a[1]*v.y+a[2]*v.z;
        y.y+=a[3]*v.x+a[4]*v.y+a[5]*v.z;
        y.z+=a[6]*v.x+a[7]*v.y+a[8]*v.z;
    }
    return warpSum(y);
}
__device__ inline V total(const V* parts,int n){
    V v{};for(int k=threadIdx.x;k<n;k+=blockDim.x)v+=parts[k];return reduce(v);
}
__global__ void start(System s){
    if(!threadIdx.x)*s.ctl={0,0,0,0,0,true,false};
}
__global__ void multiply(System s){
    const int row=index()/32;
    const V* x=s.ctl->verify?s.x:s.p;
    V part{};
    if(row<s.n){
        const V y=product(s,row,x);
        if(threadIdx.x%32==0){s.ap[row]=y;part.x=dot(x[row],y);}
    }
    const V sum=reduce(part);
    if(!threadIdx.x)s.parts[blockIdx.x]=sum;
}
__global__ void stepLength(System s,int size){
    if(s.ctl->verify)return;
    V sum=total(s.parts,size);
    if(!threadIdx.x){
        if(!(sum.x>0)||!isfinite(sum.x)){fail(s.report,8);s.ctl->alpha=0;return;}
        s.ctl->alpha=s.ctl->rho/sum.x;
    }
}
__global__ void update(System s){
    int i=index();V metrics{};
    if(i<s.n){
        const bool verify=s.ctl->verify;
        const V r=verify?s.rhs[i]-s.ap[i]:s.r[i]-s.ap[i]*s.ctl->alpha;
        if(!verify)s.x[i]+=s.p[i]*s.ctl->alpha;
        V z=s.inverse[i]*r;s.r[i]=r;s.z[i]=z;
        metrics={dot(r,z),dot(r,r),verify?dot(s.rhs[i],s.rhs[i]):0};
    }
    V sum=reduce(metrics);
    if(!threadIdx.x)s.parts[blockIdx.x]=sum;
}
__global__ void decide(System s,int size,cudaGraphConditionalHandle loop){
    const V norm=total(s.parts,size);
    if(threadIdx.x)return;
    Control& c=*s.ctl;
    auto& r=*s.report;
    bool again=true;
    if(!finite(norm))fail(&r,8);
    if(c.verify){
        c.zero=norm.z==0;
        c.target=norm.z*1.e-20;
        r.relativeResidual=c.zero?0:sqrt(norm.y/norm.z);
        again=!c.zero&&norm.y>c.target;
        if(again&&r.iterations>=s.limit)fail(&r,9);
        c.beta=0;c.verify=false;
    }else{
        ++r.iterations;
        c.verify=norm.y<=c.target||r.iterations>=s.limit;
        c.beta=norm.x/c.rho;
    }
    c.rho=norm.x;
    if(again&&!c.verify&&!(norm.x>0))fail(&r,8);
    cudaGraphSetConditional(loop,again&&!r.failure);
}
__global__ void direction(System s){
    const int i=index();if(i>=s.n)return;
    if(s.ctl->zero)s.x[i]={};
    else if(!s.ctl->verify){
        const double beta=s.ctl->beta;
        s.p[i]=beta==0?s.z[i]:s.z[i]+s.p[i]*beta;
    }
}
// Recompute b-Ax for every candidate convergence. A failed check restarts
// PCG from that residual. The next window reuses x and the graph executable.
template<class Prepare,class Publish>
cudaGraphExec_t makeSolver(System s,cudaStream_t stream,int threads,Prepare prepare,Publish publish){
    using namespace ugkp::gpu::executionGraphDetail;
    cudaGraph_t graph=nullptr,body=nullptr;cudaGraphExec_t exec=nullptr;
    checked(cudaGraphCreate(&graph,0));
    try{
        cudaGraphConditionalHandle loop;
        checked(cudaGraphConditionalHandleCreate(&loop,graph,1,cudaGraphCondAssignDefault));
        auto init=appendRecorded(graph,{},stream,[&]{prepare();start<<<1,1,0,stream>>>(s);});
        const auto complete=addWhile(graph,loop,{init},body);
        const int vectors=(s.n+threads-1)/threads;
        appendRecorded(body,{},stream,[&]{
            multiply<<<s.partCount,threads,0,stream>>>(s);
            stepLength<<<1,threads,0,stream>>>(s,s.partCount);
            update<<<vectors,threads,0,stream>>>(s);
            decide<<<1,threads,0,stream>>>(s,vectors,loop);
            direction<<<vectors,threads,0,stream>>>(s);
        });
        appendRecorded(graph,{complete},stream,publish);
        checked(cudaGraphInstantiate(&exec,graph,0));
    }catch(...){cudaGraphDestroy(graph);throw;}
    cudaGraphDestroy(graph);return exec;
}

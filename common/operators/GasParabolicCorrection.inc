namespace parabolic {
using R=GPU_OPERATOR_REAL;
using Scheme=ugkwp::transport::DefectScheme<R>;
using Work=ugkwp::transport::DefectView<R>;
using Increment=ugkwp::transport::SpecificIncrement<R>;

template<class Cell> __global__ void refreshEdges(Cell* sp,Work w) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    const int f=blockIdx.x*blockDim.x+threadIdx.x;
    if(f>=s.nInternalFaces)return;
    const int i=s.faceOwner[f],j=s.faceNeighbour[f];
    if(i<0 || i>=s.nCells || j<0 || j>=s.nCells) {
        gasStencilIndexFailure(s,i,i<0||i>=s.nCells?i:j,30021);return;
    }
    w.edge[f]=gasDiffusiveConductance<false>(s,f,i,j);
}

__device__ inline void addCell(Work w,int c) {
    if(!atomicCAS(w.marked+c,0,1))w.cells[atomicAdd(w.count,1)]=c;
}

template<class Cell,bool Fresh>
__global__ void activate(Cell* sp,Work w,GPU_OPERATOR_TIME stepDt,bool adaptive) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=s.nCells)return;
    const R dt=R(ugkwp::gasCellTimeStep(s,c,stepDt));
    R volume=s.V[c];
    if(ugkwp::gasMovingGeometry(s)) {
        R oldVolume,newVolume;
        if(!ugkwp::gasGeometryCellVolumes(s,c,dt,oldVolume,newVolume)) {
            ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::InvalidGeometry);return;
        }
        volume=oldVolume;
    }
    const R mass=s.rho[c]*ugkwp::gasCellAperture(s,c)*volume;
    if(!(mass>0 && dt>0) || !ugkwp::gasFinite(mass)) {
        gasCellPhysicalDiagnostic(s,c,30,ugkp::diagnostics::Code::InvalidPhysicalState,mass);return;
    }
    const R scale=dt/mass;
    R conductance=0;
    const int start=s.cellPlaneStart[c],count=s.cellPlaneCount[c];
    if constexpr(Fresh)conductance=w.rate[c].internal;
    else {
        if(!gasStencilRangeValid(s,c,start,count))return;
        for(int p=start;p<start+count;++p) {
            const int f=s.cellFaceId[p];
            if(!gasStencilFaceValid(s,c,f))return;
            if(f<s.nInternalFaces)conductance+=w.edge[f]*ugkwp::gasFaceAperture(s,f);
        }
    }
    const R internal=scale*conductance;
    const R other=adaptive?scale*w.rate[c].other:R(.5);
    if(!(internal>=0 && internal<=Scheme::bound()*(R(1)+R(64)*GPU_REAL_EPSILON))
        || !(other>=0) || !ugkwp::gasFinite(other)) {
        using namespace ugkp::diagnostics;
        if(s.diagnostics)recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,2627,30,0,
            EntityKind::Cell,c,0,internal,Scheme::bound(),0,Quantity::LinearSystem));
        ugkwp::gasRecordCellFailure(s,c,ugkwp::GasTransportCode::SourceStepLimit);return;
    }
    const R a=Scheme::activeFraction(internal,other);
    w.weight[c]={a,scale};
    if(!(a>0))return;
    const int bucket=Scheme::branch(internal);
    if(bucket)atomicMax(w.branch,bucket);
    addCell(w,c);
    for(int p=start;p<start+count;++p) {
        const int f=s.cellFaceId[p];
        if(f<s.nInternalFaces) {
            const int n=s.faceOwner[f]==c?s.faceNeighbour[f]:s.faceOwner[f];
            if(n<0||n>=s.nCells){gasStencilIndexFailure(s,c,n,30021);return;}
            addCell(w,n);
        }
    }
}

struct StageWeights {R value[Scheme::branches];};

__device__ inline R stepWeight(R coefficient,const int*){return coefficient;}
__device__ inline R stepWeight(StageWeights coefficients,const int* branch){return coefficients.value[*branch];}

template<class Cell,class Weight>
__global__ void prepare(Cell* sp,Work w,Weight step) {
    const R coefficient=stepWeight(step,w.branch);
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    const int total=*w.count;
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<total;t+=blockDim.x*gridDim.x) {
        const int c=w.cells[t];
        const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
        R dm=0;Increment b{};
        for(int p=begin;p<end;++p) {
            const int f=s.cellFaceId[p];
            const R sign=(s.faceOwner[f]==c?R(-1):R(1))*ugkwp::gasFaceAperture(s,f);
            dm+=sign*s.gasPhiRho[f];
            b.q[0]+=sign*s.gasPhiRhoUx[f];
            b.q[1]+=sign*s.gasPhiRhoUy[f];
            b.q[2]+=sign*s.gasPhiRhoUz[f];
            b.q[3]+=sign*s.gasPhiRhoE[f];
            b.q[4]+=sign*s.sstPhiRhoK[f];
            b.q[5]+=sign*s.sstPhiRhoOmega[f];
        }
        b=ugkwp::transport::specificRhs<R>(b,dm,s.Ux[c],s.Uy[c],s.Uz[c],
            s.rhoE[c]/s.rho[c],s.k[c],s.omega[c],w.weight[c].dtOverMass);
        w.rhs[c]=b;
        #pragma unroll
        for(int j=0;j<6;++j)b.q[j]*=coefficient;
        w.a[c]=b;
    }
}

template<class Cell,class Weight>
__global__ void sweep(Cell* sp,Work w,const Increment* previous,Increment* next,Weight step) {
    const R coefficient=stepWeight(step,w.branch);
    if(coefficient==R(0))return;
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    const auto& s=*sp;
    const int total=*w.count;
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<total;t+=blockDim.x*gridDim.x) {
        const int c=w.cells[t];
        const auto x=previous[c];const auto weight=w.weight[c];
        const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
        Increment action{};
        for(int p=begin;p<end;++p) {
            const int f=s.cellFaceId[p];
            if(f>=s.nInternalFaces)continue;
            const int n=s.faceOwner[f]==c?s.faceNeighbour[f]:s.faceOwner[f];
            const R g=Scheme::faceWeight(w.edge[f],weight.fraction,w.weight[n].fraction);
            if(!(g>0))continue;
            const R a=g*ugkwp::gasFaceAperture(s,f);
            const auto y=previous[n];
            #pragma unroll
            for(int j=0;j<6;++j)action.q[j]+=a*(x.q[j]-y.q[j]);
        }
        const auto rhs=w.rhs[c];
        #pragma unroll
        for(int j=0;j<6;++j)action.q[j]=Scheme::sweep(x.q[j],rhs.q[j],
            weight.dtOverMass*action.q[j],coefficient);
        next[c]=action;
    }
}

template<class Cell>
__global__ void publish(Cell* sp,Work w,const Increment* solution) {
    if(!ugkp::diagnostics::blockMayProceed(sp->diagnostics))return;
    auto& s=*sp;
    const int total=*w.count;
    for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<total;t+=blockDim.x*gridDim.x) {
        const int i=w.cells[t];
        const R a=w.weight[i].fraction;
        const int begin=s.cellPlaneStart[i],end=begin+s.cellPlaneCount[i];
        for(int p=begin;p<end;++p) {
            const int f=s.cellFaceId[p];
            if(f>=s.nInternalFaces || s.faceOwner[f]!=i)continue;
            const int j=s.faceNeighbour[f];
            const R g=Scheme::faceWeight(w.edge[f],a,w.weight[j].fraction);
            if(!(g>0))continue;
            const auto q=ugkwp::transport::defectFaceFlux<R>(solution[i],solution[j],g,
                s.Ux[i]+s.Ux[j],s.Uy[i]+s.Uy[j],s.Uz[i]+s.Uz[j]);
            s.gasPhiRhoUx[f]+=q.q[0];s.gasPhiRhoUy[f]+=q.q[1];s.gasPhiRhoUz[f]+=q.q[2];
            s.gasPhiRhoE[f]+=q.q[3];
            s.sstPhiRhoK[f]+=q.q[4];s.sstPhiRhoOmega[f]+=q.q[5];
        }
    }
}

struct StepTable {
    StageWeights stage[Scheme::stages(Scheme::branches-1)]{};
    StepTable(){
        for(int branch=0;branch<Scheme::branches;++branch)
            for(int j=0;j<Scheme::stages(branch);++j)stage[j].value[branch]=Scheme::coefficient(j,branch);
    }
};

#if CUDART_VERSION >= 12080
__global__ void selectIterations(const int* count,const int* branch,cudaGraphConditionalHandle handle) {
    cudaGraphSetConditional(handle,*count?*branch:Scheme::branches);
}

struct CorrectionGraph {
    cudaGraph_t graph=nullptr;
    cudaGraphNode_t tail=nullptr;
    int blocks,threads;
    template<class Kernel,class... Args>
    cudaError_t append(Kernel kernel,Args... args) {
        void* values[]={static_cast<void*>(&args)...};
        cudaKernelNodeParams params{};
        params.func=reinterpret_cast<void*>(kernel);
        params.gridDim=dim3(blocks);params.blockDim=dim3(threads);params.kernelParams=values;
        const auto previous=tail;
        return cudaGraphAddKernelNode(&tail,graph,previous?&previous:nullptr,previous?1:0,&params);
    }
};

template<class Cell>
cudaError_t recordCorrection(Cell* sp,Work w,int blocks,int threads,cudaStream_t stream,
    cudaGraph_t graph,const StepTable& weights) {
    cudaGraphConditionalHandle handle;
    auto status=cudaGraphConditionalHandleCreate(&handle,graph,0,cudaGraphCondAssignDefault);
    if(status!=cudaSuccess)return status;
    selectIterations<<<1,1,0,stream>>>(w.count,w.branch,handle);
    cudaStreamCaptureStatus capture;
    const cudaGraphNode_t* dependencies=nullptr;
    std::size_t count=0;
#if CUDART_VERSION >= 13000
    status=cudaStreamGetCaptureInfo(stream,&capture,nullptr,&graph,&dependencies,nullptr,&count);
#else
    status=cudaStreamGetCaptureInfo_v2(stream,&capture,nullptr,&graph,&dependencies,&count);
#endif
    if(status!=cudaSuccess)return status;
    cudaGraphNode_t node=nullptr;
    cudaGraphNodeParams params{};
    params.type=cudaGraphNodeTypeConditional;
    params.conditional.handle=handle;
    params.conditional.type=cudaGraphCondTypeSwitch;
    params.conditional.size=Scheme::branches+1;
#if CUDART_VERSION >= 13000
    status=cudaGraphAddNode(&node,graph,dependencies,nullptr,count,&params);
#else
    status=cudaGraphAddNode(&node,graph,dependencies,count,&params);
#endif
    if(status!=cudaSuccess)return status;
    for(int which=0;which<Scheme::branches;++which) {
        CorrectionGraph body{params.conditional.phGraph_out[which],nullptr,blocks,threads};
        status=body.append(prepare<Cell,R>,sp,w,weights.stage[0].value[which]);
        if(status!=cudaSuccess)return status;
        auto* previous=w.a;auto* next=w.b;
        for(int j=1;j<Scheme::stages(which);++j) {
            status=body.append(sweep<Cell,R>,sp,w,previous,next,weights.stage[j].value[which]);
            if(status!=cudaSuccess)return status;
            auto* tmp=previous;previous=next;next=tmp;
        }
        status=body.append(publish<Cell>,sp,w,previous);
        if(status!=cudaSuccess)return status;
    }
    cudaGraphNode_t empty;
    status=cudaGraphAddEmptyNode(&empty,params.conditional.phGraph_out[Scheme::branches],nullptr,0);
    if(status!=cudaSuccess)return status;
#if CUDART_VERSION >= 13000
    return cudaStreamUpdateCaptureDependencies(stream,&node,nullptr,1,cudaStreamSetCaptureDependencies);
#else
    return cudaStreamUpdateCaptureDependencies(stream,&node,1,cudaStreamSetCaptureDependencies);
#endif
}
#endif

template<class Host>
cudaError_t correct(Host* s,GPU_OPERATOR_TIME dt,bool fresh) {
    const auto w=s->transportScratch;
    if(!w.count || !w.branch || w.gridLimit<=0)return cudaErrorInvalidDevicePointer;
    const auto stream=s->gasCaptureStream;
    const int block=s->fixedCellBlockThreads,faceBlock=s->fixedFaceBlockThreads;
    const int cells=(s->nCells+block-1)/block;
    const int active=cells<w.gridLimit?cells:w.gridLimit;
    const bool adaptive=s->transportPolicy.diffusionWeight>0;
    auto status=cudaMemsetAsync(w.branch,0,(std::size_t(s->nCells)+2)*sizeof(int),stream);
    if(status!=cudaSuccess)return status;
    if(fresh)
        activate<std::remove_pointer_t<decltype(s->deviceState)>,true><<<cells,block,0,stream>>>(
            s->deviceState,w,dt,adaptive);
    else {
        if(s->nInternalFaces)
            refreshEdges<<<(s->nInternalFaces+faceBlock-1)/faceBlock,faceBlock,0,stream>>>(s->deviceState,w);
        activate<std::remove_pointer_t<decltype(s->deviceState)>,false><<<cells,block,0,stream>>>(
            s->deviceState,w,dt,adaptive);
    }
    static const StepTable weights;
#if CUDART_VERSION >= 12080
    cudaStreamCaptureStatus capture=cudaStreamCaptureStatusNone;
    cudaGraph_t graph=nullptr;
    if(stream) {
#if CUDART_VERSION >= 13000
        status=cudaStreamGetCaptureInfo(stream,&capture,nullptr,&graph,nullptr,nullptr,nullptr);
#else
        status=cudaStreamGetCaptureInfo_v2(stream,&capture,nullptr,&graph,nullptr,nullptr);
#endif
        if(status!=cudaSuccess)return status;
        if(capture==cudaStreamCaptureStatusActive)
            return recordCorrection(s->deviceState,w,active,block,stream,graph,weights);
    }
#endif
    prepare<<<active,block,0,stream>>>(s->deviceState,w,weights.stage[0]);
    auto* previous=w.a;auto* next=w.b;
    for(int j=1;j<Scheme::stages(Scheme::branches-1);++j) {
        sweep<<<active,block,0,stream>>>(s->deviceState,w,previous,next,weights.stage[j]);
        auto* tmp=previous;previous=next;next=tmp;
    }
    publish<<<active,block,0,stream>>>(s->deviceState,w,previous);
    return cudaGetLastError();
}
}

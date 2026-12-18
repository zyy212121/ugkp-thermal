

#include "HarmonicSweepCorrection.H"
#include "ExecutionGraph.cuh"
namespace ugkp { namespace gpu { namespace geometry { namespace {
#include "ConservativeSweep.cuh"
__global__ void beginHarmonicSweep(const HarmonicSweepDeviceProblem* input,
    HarmonicSweepDeviceProblem* operation,int points,int rows,int columns,int planar,
    HarmonicSweepStatus* state){
    *state={};*operation=*input;auto& p=*operation;
    if(p.planarCount==-1)p.planarCount=planar;
    const int faces=rows-3*planar;
    if(p.planarCount<0||p.planarCount>planar){state->error=1;return;}
    state->rows=faces+3*p.planarCount;
    if(p.columns<0||p.columns>columns||(points&&(!p.old||!p.endpoint))
        ||(p.columns&&!p.modes)||(state->rows&&!p.rhs)||(faces&&!p.scales)
        ||(p.planarCount&&!p.planar))state->error=1;
}
__global__ void copyHarmonicSweepCoordinates(int count,const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,Point* old){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)old[i]=state->error?Point{}:input->old[i];
}
__global__ void initializeHarmonicPass(HarmonicSweepStatus* state,const HarmonicSweepDeviceProblem* input,
    int firstMode,const int* acceptedSteps,cudaGraphConditionalHandle handle){
    const bool usePrefix=!acceptedSteps||*acceptedSteps>0;
    state->mode=state->error||!usePrefix?0:min(firstMode,input->columns);
    cudaGraphSetConditional(handle,!state->error&&state->mode<input->columns);
}
__global__ void clearHarmonicBoundary(int count,Point* boundary){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)boundary[i]={};
}
__global__ void seedHarmonicBoundary(int count,const HarmonicSweepDeviceProblem* input,
    HarmonicSweepStatus* state,Point* boundary){
    if(state->error)return;const auto mode=input->modes[state->mode];
    if(mode.point<0||mode.point>=count||mode.partner< -1||mode.partner>=count
        ||!isfinite(mode.displacement.x)||!isfinite(mode.displacement.y)||!isfinite(mode.displacement.z)){
        state->error=1;state->failedMode=state->mode;state->errorPoint=mode.point;return;}
    if(boundary){boundary[mode.point]=mode.displacement;if(mode.partner>=0)boundary[mode.partner]=mode.displacement;}
    ++state->modeSolves;
}
__global__ void acceptHarmonicMode(int pass,const HarmonicSweepDeviceProblem* input,
    HarmonicSweepStatus* state,const HarmonicDeviceStatus* report,HarmonicDeviceStatus* history,
    const Point* old,const Point* mode,const double* coefficients,SweepLinearizationDeviceInput* sweep,
    cudaGraphConditionalHandle handle){
    *sweep={old,input->endpoint,mode,input->scales,input->planar,0,false,input->planarCount};
    const int current=state->mode++;
    if(!state->error){
        history[state->modeSolves-1]=*report;
        if(report->errorPoint>=0){state->error=2;state->failedMode=current;state->errorPoint=report->errorPoint;}
        else{sweep->coefficient=pass?coefficients[current]:0;sweep->active=true;}
    }
    cudaGraphSetConditional(handle,!state->error&&state->mode<input->columns);
}
__global__ void storeHarmonicColumn(const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,const double* column,double* matrix,
    int points,int retainedColumns,const Point* mode,Point* retained){
    if(state->error)return;
    const int current=state->mode-1;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<state->rows){
        const auto layout=qrLayout<true>(state->rows,input->columns);
        matrix[layout.index(i,current)]=column[i];
    }
    if(i<points&&current<retainedColumns)
        retained[std::size_t(current)*points+i]=mode[i];
}
__global__ void relinearizeHarmonicModes(const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,int points,int faceCount,TopologyView topology,
    const int* faces,const Point* old,const Point* retained,double* matrix){
    const int count=state->mode;
    if(blockIdx.y>=count)return;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const auto layout=qrLayout<true>(state->rows,input->columns);
    for(int j=blockIdx.y;j<count;j+=gridDim.y){
        const auto* mode=retained+std::size_t(j)*points;
        SweepLinearizationDeviceInput p{old,input->endpoint,mode,input->scales,input->planar,0,true,input->planarCount};
        linearizeSweepRow(i,faceCount,input->planarCount,topology,p,faces,matrix+layout.index(0,j),layout.rowStride);
    }
}
__global__ void applyRetainedHarmonicModes(const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,int points,int retainedColumns,
    const Point* modes,const double* coefficients,Point* correction){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=points||!state->linearValid)return;
    const int count=min(retainedColumns,input->columns);
    Point sum{};
    for(int j=0;j<count;++j)sum+=modes[std::size_t(j)*points+i]*coefficients[j];
    correction[i]=sum;
}
__global__ void bindHarmonicQr(int rows,const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,const double* matrix,MinimumNormDeviceProblem* qr,double* hardRhs){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(!i)*qr={state->error?0:state->rows,state->error?0:input->columns,input->rankTolerance,
        matrix,hardRhs?hardRhs:input->rhs};
    if(hardRhs&&i<state->rows&&!state->error)hardRhs[i]=input->rhs[i];
}
__global__ void acceptHarmonicQr(const HarmonicSweepDeviceProblem* input,HarmonicSweepStatus* state,
    MinimumNormDeviceView qr){
    // A failed factorization has not started the correction pass.
    if(state->error){if(!threadIdx.x)state->mode=0;return;}
    const int rank=qr.status->rank,error=qr.status->error;
    bool invalid=error!=0;
    if(!invalid){
        for(std::size_t r=std::size_t(rank)+threadIdx.x;r<std::size_t(state->rows);r+=blockDim.x)
            invalid|=!isfinite(qr.rhs[r]);
        for(std::size_t c=threadIdx.x;c<std::size_t(input->columns);c+=blockDim.x)
            invalid|=!isfinite(qr.delta[c]);
    }
    const bool rejected=__syncthreads_or(invalid);
    if(threadIdx.x)return;
    state->rank=rank;state->linearInitialized=error!=1;
    if(rejected){state->error=3;state->mode=0;return;}
    state->linearValid=1;state->mode=input->columns;
}
__global__ void bindBorrowedHarmonicProblem(HarmonicSweepDeviceProblem definition,const Point* endpoint,
    const double* rhs,const double* tolerance,double rankTolerance,SweepPlanarityView layout,HarmonicSweepDeviceProblem* output){
    definition.endpoint=endpoint;definition.rhs=rhs;definition.consistencyTolerance=*tolerance;
    definition.rankTolerance=rankTolerance;
    if(layout.count){definition.planar=layout.planar;definition.planarCount=*layout.count;}
    *output=definition;
}
__global__ void copyHarmonicProblem(const HarmonicSweepDeviceProblem* input,HarmonicSweepDeviceProblem* out){*out=*input;}
}
struct HarmonicSweepCorrection::Implementation {
    int points=0,rows=0,columns=0,planarCount=0,hostRows=0;
    cudaStream_t stream=nullptr;cudaGraphExec_t executable=nullptr;
    PinnedTransferQueue transfer;
    std::unique_ptr<HarmonicPointMotion> harmonic;
    std::unique_ptr<ResidentSweepLinearization> sweep;
    std::unique_ptr<ResidentDenseMinimumNorm> qr;
    std::unique_ptr<RecessionWorkspace> projection;
    Array<Point> old,endpoint,boundary;
    Array<double> scales,rhs;
    Array<Point> retainedModes;
    int retainedColumns=0;
    Array<PlanarConstraint> planar;
    Array<HarmonicBoundaryMode> modes;
    Array<HarmonicSweepDeviceProblem> input,operation;
    Array<SweepLinearizationDeviceInput> sweepInput;
    Array<MinimumNormDeviceProblem> qrInput;
    Array<HarmonicSweepStatus> state;
    Array<HarmonicDeviceStatus> reports;
    HarmonicSweepDeviceProblem hostInput;
    explicit Implementation(const HarmonicSweepDefinition& definition,int capacity){
        if(definition.faces.size()!=definition.scales.size()||definition.points.size()>std::size_t(INT_MAX)
            ||definition.modes.size()>std::size_t(INT_MAX)/2)
            throw std::invalid_argument("harmonic sweep definition shape mismatch");
        if(capacity<0||std::size_t(capacity)<definition.planar.size())throw std::invalid_argument("harmonic sweep plane capacity mismatch");
        points=definition.points.size();columns=definition.modes.size();planarCount=capacity;hostRows=definition.faces.size()+3*definition.planar.size();
        sweep.reset(new ResidentSweepLinearization(definition.topology,points,definition.faces,planarCount));
        rows=definition.faces.size()+3*std::size_t(planarCount);
        harmonic.reset(new HarmonicPointMotion(definition));
        qr.reset(new ResidentDenseMinimumNorm(rows,columns));
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));transfer.bind(stream);
        PinnedTransferQueue::Operation pending(transfer);
        scales.upload(definition.scales,transfer);
        planar.upload(definition.planar,transfer);modes.upload(definition.modes,transfer);
        old.reserve(points);endpoint.reserve(points);rhs.reserve(rows);
        if(harmonic->data_->width==1)boundary.reserve(points);
        if(!definition.recessionGroups.empty())
            projection.reset(new RecessionWorkspace(definition,columns,rhs.pointer,transfer));
        // Reuse at most the space formerly needed by the row-major Jacobian.
        // A mode depends on the frozen geometry and boundary data in this solve.
        // Keep a prefix for replay after QR and stream any remaining modes.
        const std::size_t jacobianBytes=std::size_t(rows)*columns*sizeof(double);
        if(points)retainedColumns=int(std::min<std::size_t>(columns,jacobianBytes/sizeof(Point)/points));
        retainedModes.reserve(std::size_t(retainedColumns)*points);
        reports.reserve(std::size_t(columns)*2);
        input.reserve(1);operation.reserve(1);sweepInput.reserve(1);qrInput.reserve(1);state.reserve(1);
        hostInput={harmonic->initialPoints(),endpoint.pointer,scales.pointer,planar.pointer,modes.pointer,rhs.pointer,
            columns,definition.harmonicTolerance,0,0,int(definition.planar.size())};transfer.finish();
    }
    HarmonicSweepResult collect(bool publishCorrection=true){
        HarmonicSweepResult result;transfer.download(&result.status,state.pointer,sizeof(result.status));transfer.finish();
        result.modes.resize(result.status.modeSolves);
        transfer.download(result.modes.data(),reports.pointer,result.modes.size()*sizeof(HarmonicDeviceStatus));
        if(result.status.linearValid){result.rhs.resize(result.status.rows);transfer.download(result.rhs.data(),qr->view().rhs,std::size_t(result.status.rows)*sizeof(double));}
        if(!result.status.error&&publishCorrection){result.correction.resize(points);transfer.download(result.correction.data(),sweep->view().correction,std::size_t(points)*sizeof(Point));}
        transfer.finish();return result;
    }
    ~Implementation(){transfer.discard();if(stream)cudaStreamSynchronize(stream);
        if(executable)cudaGraphExecDestroy(executable);if(stream)cudaStreamDestroy(stream);}
};
HarmonicSweepCorrection::HarmonicSweepCorrection(const HarmonicSweepDefinition& definition):HarmonicSweepCorrection(definition,definition.planar.size()){}
HarmonicSweepCorrection::HarmonicSweepCorrection(const HarmonicSweepDefinition& definition,int capacity):data_(new Implementation(definition,capacity)){}
HarmonicSweepCorrection::~HarmonicSweepCorrection()=default;
HarmonicSweepDeviceView HarmonicSweepCorrection::view()const{
    const auto& d=*data_;return {d.sweep->view().correction,d.state.pointer,d.reports.pointer,d.qr->view()};
}
ExecutionGraphNode HarmonicSweepCorrection::appendTo(ExecutionGraph graph,ExecutionGraphNode dependency,
    const HarmonicSweepDeviceProblem* problem,bool snapshotRequest){
    return appendFit(graph,dependency,problem,snapshotRequest,nullptr);
}
ExecutionGraphNode HarmonicSweepCorrection::appendFit(ExecutionGraph graph,ExecutionGraphNode dependency,
    const HarmonicSweepDeviceProblem* problem,bool snapshotRequest,const int* acceptedSteps){
    auto& d=*data_;using executionGraphDetail::appendCaptured;using executionGraphDetail::addWhile;
    auto* matrix=d.qr->assemblyMatrix();
    auto* solution=d.projection?d.projection->solution.pointer:d.qr->view().delta;
    auto previous=appendCaptured(graph,dependency?std::vector<cudaGraphNode_t>{dependency}:std::vector<cudaGraphNode_t>{},d.stream,[&]{
        // A direct solve is one fit. The nested Newton graph snapshots once
        // outside its loop so all iterations see the same physical request.
        if(d.projection&&snapshotRequest)d.projection->begin(d.stream);
        beginHarmonicSweep<<<1,1,0,d.stream>>>(problem,d.operation.pointer,d.points,d.rows,d.columns,d.planarCount,d.state.pointer);
        if(d.points)copyHarmonicSweepCoordinates<<<(d.points-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,d.stream>>>(d.points,d.operation.pointer,d.state.pointer,d.old.pointer);
        d.harmonic->prepareDeviceGeometry(d.old.pointer,d.stream);
        d.sweep->resetCorrection(d.stream);
    });
    for(int pass=0;pass<2;++pass){
        if(pass){
            previous=appendCaptured(graph,{previous},d.stream,[&]{
                auto* fit=d.projection.get();
                const int width=128;
                bindHarmonicQr<<<fit?(d.rows+width-1)/width:1,fit?width:1,0,d.stream>>>(
                    d.rows,d.operation.pointer,d.state.pointer,matrix,d.qrInput.pointer,fit?fit->fit.hardRhs:nullptr);
                if(fit){
                    const dim3 shape(d.columns/width+1,std::min(65535,fit->fit.bodies));
                    splitRecessionRows<<<shape,width,0,d.stream>>>(fit->fit,d.operation.pointer,d.state.pointer,matrix);
                }
                d.qr->solve(d.qrInput.pointer,d.stream);
                if(fit){
                    const auto work=fit->fit;
                    auto* transpose=fit->dual->assemblyMatrix();
                    checked(cudaMemsetAsync(work.solution,0,d.columns*sizeof(double),d.stream));
                    projectRecessionRows<<<(work.faces+3)/4,width,0,d.stream>>>(work,d.operation.pointer,
                        d.state.pointer,d.qr->view(),transpose);
                    bindRecessionTranspose<<<1,1,0,d.stream>>>(work,d.operation.pointer,d.state.pointer,d.qr->view(),transpose);
                    fit->dual->solve(work.transpose,d.stream);
                    solveRecessionFit<<<1,width,0,d.stream>>>(work,d.operation.pointer,d.state.pointer,d.qr->view(),fit->dual->view());
                    publishRecessionFit<<<work.bodies,width,0,d.stream>>>(work,d.operation.pointer,d.state.pointer);
                }
                acceptHarmonicQr<<<1,workPlan().reductionBlockThreads,0,d.stream>>>(d.operation.pointer,d.state.pointer,d.qr->view());
                if(d.retainedColumns){
                    const int block=workPlan().faceBlockThreads;
                    applyRetainedHarmonicModes<<<(d.points-1)/block+1,block,0,d.stream>>>(
                        d.operation.pointer,d.state.pointer,d.points,d.retainedColumns,
                        d.retainedModes.pointer,solution,d.sweep->correctionStorage());
                }
            });
            if(d.retainedColumns==d.columns)break;
        }
        cudaGraphConditionalHandle handle;checked(cudaGraphConditionalHandleCreate(&handle,graph,0,cudaGraphCondAssignDefault));
        previous=appendCaptured(graph,{previous},d.stream,[&]{
            const int batch=d.harmonic->data_->width;
            const int reusable=d.columns==d.retainedColumns?d.columns:d.retainedColumns/batch*batch;
            const int first=pass?d.retainedColumns:(acceptedSteps?reusable:0);
            initializeHarmonicPass<<<1,1,0,d.stream>>>(d.state.pointer,d.operation.pointer,first,pass?nullptr:acceptedSteps,handle);
            if(!pass&&first){
                const auto& sweep=*d.sweep->data_;
                const int threads=workPlan().faceBlockThreads;
                const int work=sweep.faceCount+sweep.planarCount;
                const dim3 shape((work-1)/threads+1,std::min(first,65535));
                relinearizeHarmonicModes<<<shape,threads,0,d.stream>>>(d.operation.pointer,d.state.pointer,
                    d.points,sweep.faceCount,sweep.view(),sweep.faces.pointer,d.old.pointer,d.retainedModes.pointer,matrix);
            }
        });
        cudaGraph_t body=nullptr;previous=addWhile(graph,handle,{previous},body);
        appendCaptured(body,{},d.stream,[&]{
            const bool batched=d.harmonic->data_->width>1;
            if(!batched&&d.points)clearHarmonicBoundary<<<(d.points-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,d.stream>>>(d.points,d.boundary.pointer);
            seedHarmonicBoundary<<<1,1,0,d.stream>>>(d.points,d.operation.pointer,d.state.pointer,batched?nullptr:d.boundary.pointer);
            const auto mode=batched?d.harmonic->data_->batchModes(d.operation.pointer,d.state.pointer,d.old.pointer,pass?d.retainedColumns:0,d.stream)
                :d.harmonic->solvePreparedDevice(d.old.pointer,d.boundary.pointer,
                &d.operation.pointer->harmonicTolerance,true,d.stream);
            acceptHarmonicMode<<<1,1,0,d.stream>>>(pass,d.operation.pointer,d.state.pointer,mode.status,d.reports.pointer,
                d.old.pointer,mode.points,solution,d.sweepInput.pointer,handle);
            if(!pass){
                d.sweep->column(d.sweepInput.pointer,d.stream);
                const int block=workPlan().faceBlockThreads;
                const int work=std::max(d.rows,d.retainedColumns?d.points:0);
                if(work)storeHarmonicColumn<<<(work-1)/block+1,block,0,d.stream>>>(
                    d.operation.pointer,d.state.pointer,d.sweep->view().column,matrix,
                    d.points,d.retainedColumns,mode.points,d.retainedModes.pointer);
            }else d.sweep->accumulate(d.sweepInput.pointer,d.stream);
        });
    }
    return previous;
}
ExecutionGraphNode HarmonicSweepCorrection::appendBorrowed(ExecutionGraph graph,ExecutionGraphNode dependency,
    const Point* endpoint,const double* rhs,const double* consistency,double rankTolerance,SweepPlanarityView layout){
    return appendNewtonStep(graph,dependency,endpoint,rhs,consistency,rankTolerance,layout,nullptr);
}
ExecutionGraphNode HarmonicSweepCorrection::appendNewtonStep(ExecutionGraph graph,ExecutionGraphNode dependency,
    const Point* endpoint,const double* rhs,const double* consistency,double rankTolerance,
    SweepPlanarityView layout,const int* acceptedSteps){
    auto& d=*data_;
    auto bound=executionGraphDetail::appendCaptured(graph,dependency?std::vector<cudaGraphNode_t>{dependency}:std::vector<cudaGraphNode_t>{},
        d.stream,[&]{bindBorrowedHarmonicProblem<<<1,1,0,d.stream>>>(d.hostInput,endpoint,rhs,consistency,rankTolerance,layout,d.input.pointer);});
    return appendFit(graph,bound,d.input.pointer,false,acceptedSteps);
}
void HarmonicSweepCorrection::solveDevice(const HarmonicSweepDeviceProblem* problem,void* rawStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(rawStream);
    copyHarmonicProblem<<<1,1,0,stream>>>(problem,d.input.pointer);checked(cudaGetLastError());
    launchStageGraph(d.executable,*this,d.input.pointer,stream);
}
HarmonicSweepResult HarmonicSweepCorrection::solveBorrowed(const Point* endpoint,const double* rhs,
    const double* consistencyTolerance,double rankTolerance,SweepPlanarityView layout,bool publishCorrection){
    auto& d=*data_;PinnedTransferQueue::Operation pending(d.transfer);
    bindBorrowedHarmonicProblem<<<1,1,0,d.stream>>>(d.hostInput,endpoint,rhs,consistencyTolerance,rankTolerance,layout,d.input.pointer);
    checked(cudaGetLastError());launchStageGraph(d.executable,*this,d.input.pointer,d.stream);return d.collect(publishCorrection);
}
HarmonicSweepResult HarmonicSweepCorrection::solve(const std::vector<Point>& endpoint,const std::vector<double>& rhs,
    double rankTolerance,double consistencyTolerance){
    auto& d=*data_;if(endpoint.size()!=std::size_t(d.points)||rhs.size()!=std::size_t(d.hostRows))
        throw std::invalid_argument("harmonic sweep solve shape mismatch");
    PinnedTransferQueue::Operation pending(d.transfer);d.endpoint.upload(endpoint,d.transfer);d.rhs.upload(rhs,d.transfer);
    d.hostInput.rankTolerance=rankTolerance;d.hostInput.consistencyTolerance=consistencyTolerance;
    d.transfer.upload(d.input.pointer,&d.hostInput,sizeof(d.hostInput));launchStageGraph(d.executable,*this,d.input.pointer,d.stream);
    return d.collect();
}
}}}

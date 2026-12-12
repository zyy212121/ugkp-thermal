// Included alongside the resident harmonic sweep kernels. Material faces
// are soft equations only within their own body's exact volume constraint.
struct RecessionFit {
    int faces,bodies;
    const int *ids,*offset;
    double *target,*rows,*rhs,*solution,*hardRhs;
    const double* original;
    MinimumNormDeviceProblem* transpose;
};

// The assembled rows are thickness / mesh length. Replace each group by
// its area-weighted mean (one exact volume row) and retain only the small
// face-by-mode block. Neither the plane rows nor side constraints are relaxed.
__global__ void splitRecessionRows(RecessionFit fit,const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,double* matrix){
    if(state->error)return;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    const int n=input->columns;
    if(j>n)return;
    const auto layout=qrLayout<true>(state->rows,n);
    for(int b=blockIdx.y;b<fit.bodies;b+=gridDim.y){
        const int start=fit.offset[b],end=fit.offset[b+1];
        double total=0,scale=0;
        for(int i=start;i<end;++i){
            const int f=fit.ids[i];
            double& value=j==n?fit.hardRhs[f]:matrix[layout.index(f,j)];
            if(j==n){
                // Re-linearize the original request, not the previous projection.
                value+=(fit.original[f]-fit.target[f])/input->scales[f];
                fit.rhs[i]=value;
            }else fit.rows[std::size_t(i)*n+j]=value;
            total+=input->scales[f]*value;
            scale+=input->scales[f];value=0;
        }
        const int f=fit.ids[start];
        (j==n?fit.hardRhs[f]:matrix[layout.index(f,j)])=total/scale;
    }
}

__device__ inline double sweepWarpSum(double v){
    for(int step=16;step;step/=2)v+=__shfl_down_sync(0xffffffffu,v,step);
    return __shfl_sync(0xffffffffu,v,0);
}

// Form B = sqrt(W) A (I - Q^T Q) without a dense null-space basis.
// Q contains the orthonormal rows of the hard system in pivot order.
__global__ void projectRecessionRows(RecessionFit fit,const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,MinimumNormDeviceView hard,double* transpose){
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    if(i>=fit.faces||state->error||hard.status->error)return;
    const int n=input->columns;
    const auto q=qrLayout<true>(state->rows,n),bt=qrLayout<true>(n,fit.faces);
    double* row=fit.rows+std::size_t(i)*n;
    double base=0,norm=0;
    for(int j=lane;j<n;j+=32){base+=row[j]*hard.delta[j];norm+=row[j]*row[j];}
    const double weight=::sqrt(input->scales[fit.ids[i]]);
    base=sweepWarpSum(base);norm=sweepWarpSum(norm);
    if(!lane)fit.rhs[i]=weight*(fit.rhs[i]-base);
    for(int pass=0;pass<2;++pass)for(int k=0;k<hard.status->rank;++k){
        const int p=hard.order[k];
        double a=0;
        for(int j=lane;j<n;j+=32)a+=hard.basis[q.index(p,j)]*row[j];
        a=sweepWarpSum(a);
        for(int j=lane;j<n;j+=32)row[j]-=a*hard.basis[q.index(p,j)];
    }
    double left=0;
    for(int j=lane;j<n;j+=32)left+=row[j]*row[j];
    const double eps=fmax(input->rankTolerance,64*std::numeric_limits<double>::epsilon());
    const double gain=sweepWarpSum(left)>norm*eps*eps?weight:0;
    for(int j=lane;j<n;j+=32){
        const double x=gain*row[j];
        row[j]=x;transpose[bt.index(j,i)]=x;
    }
}
__global__ void bindRecessionTranspose(RecessionFit fit,const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state,MinimumNormDeviceView hard,double* matrix){
    const int n=input->columns;
    const bool valid=!state->error&&!hard.status->error;
    *fit.transpose={valid?n:0,valid?fit.faces:0,input->rankTolerance,matrix,fit.solution};
}

__device__ inline double sweepBlockSum(double v){
    __shared__ double sums[32];
    const int lane=threadIdx.x%32;
    v=sweepWarpSum(v);
    if(!lane)sums[threadIdx.x/32]=v;
    __syncthreads();
    double result=sweepWarpSum(lane<blockDim.x/32?sums[lane]:0.);
    __syncthreads();
    return result;
}

// Pivoted QR of B^T's rows gives an orthonormal basis of range(B).
// Back substitution uses original columns of B, avoiding normal equations.
// The final residual is the part of the requested profile outside this range.
__global__ void solveRecessionFit(RecessionFit fit,const HarmonicSweepDeviceProblem* input,
    HarmonicSweepStatus* state,MinimumNormDeviceView hard,MinimumNormDeviceView dual){
    if(state->error||hard.status->error)return;
    const int n=input->columns,t=threadIdx.x;
    const auto bt=qrLayout<true>(n,fit.faces),q=qrLayout<true>(state->rows,n);
    if(dual.status->error){if(!t)state->error=3;return;}
    for(int k=dual.status->rank-1;k>=0;--k){
        const int p=dual.order[k];
        double a=0,d=0;
        for(int i=t;i<fit.faces;i+=blockDim.x){
            const double u=dual.basis[bt.index(p,i)];
            a+=u*fit.rhs[i];d+=u*fit.rows[std::size_t(i)*n+p];
        }
        a=sweepBlockSum(a);d=sweepBlockSum(d);
        const double x=a/d;
        if(!isfinite(x)){if(!t)state->error=3;return;}
        if(!t)fit.solution[p]=x;
        for(int i=t;i<fit.faces;i+=blockDim.x)fit.rhs[i]-=x*fit.rows[std::size_t(i)*n+p];
    }
    __syncthreads();
    // A basic solution of the projected system still needs the projector.
    for(int pass=0;pass<2;++pass)for(int k=0;k<hard.status->rank;++k){
        const int p=hard.order[k];
        double v=0;
        for(int j=t;j<n;j+=blockDim.x)v+=hard.basis[q.index(p,j)]*fit.solution[j];
        v=sweepBlockSum(v);
        for(int j=t;j<n;j+=blockDim.x)fit.solution[j]-=hard.basis[q.index(p,j)]*v;
    }
    for(int j=t;j<n;j+=blockDim.x){
        fit.solution[j]+=hard.delta[j];
        if(!isfinite(fit.solution[j]))atomicExch(&state->error,3);
    }
}

// Remove only the zero-integral shape component, even in finite precision.
// Any defect in the body integral must still pass the volume certificate.
__global__ void publishRecessionFit(RecessionFit fit,const HarmonicSweepDeviceProblem* input,
    const HarmonicSweepStatus* state){
    if(state->error)return;
    const int b=blockIdx.x,t=threadIdx.x,first=fit.offset[b],end=fit.offset[b+1];
    double total=0,area=0;
    for(int i=first+t;i<end;i+=blockDim.x){
        const double s=input->scales[fit.ids[i]];
        area+=s;total+=fit.rhs[i]*::sqrt(s);
    }
    total=sweepBlockSum(total);area=sweepBlockSum(area);
    for(int i=first+t;i<end;i+=blockDim.x){
        const int f=fit.ids[i];const double s=input->scales[f];
        fit.target[f]=fit.original[f]-(fit.rhs[i]*::sqrt(s)-s*(total/area));
    }
}

struct RecessionWorkspace {
    Array<int> ids,offset;
    Array<double> rows,rhs,solution,original;
    Array<MinimumNormDeviceProblem> input;
    std::unique_ptr<ResidentDenseMinimumNorm> dual;
    RecessionFit fit{};
    void begin(cudaStream_t stream){
        checked(cudaMemcpyAsync(original.pointer,fit.target,original.capacity*sizeof(double),cudaMemcpyDeviceToDevice,stream));
    }
    RecessionWorkspace(const HarmonicSweepDefinition& d,int columns,double* hardRhs,PinnedTransferQueue& transfer){
        std::vector<int> active,starts{0};
        for(const auto& group:d.recessionGroups)if(!group.empty()){
            active.insert(active.end(),group.begin(),group.end());starts.push_back(int(active.size()));
        }
        if(active.empty()||!d.adjustedTargets||!columns)throw std::invalid_argument("empty recession fit");
        std::vector<unsigned char> seen(d.faces.size());
        for(int f:active)if(f<0||std::size_t(f)>=seen.size()||seen[f]++||!(d.scales[f]>0)||!isfinite(d.scales[f]))
            throw std::invalid_argument("invalid recession fit row");
        dual.reset(new ResidentDenseMinimumNorm(columns,int(active.size())));
        original.reserve(d.faces.size());
        rows.reserve(active.size()*columns);rhs.reserve(active.size());solution.reserve(columns);input.reserve(1);
        ids.upload(active,transfer);offset.upload(starts,transfer);
        fit={int(active.size()),int(starts.size())-1,ids.pointer,offset.pointer,d.adjustedTargets,
            rows.pointer,rhs.pointer,solution.pointer,hardRhs,original.pointer,input.pointer};
    }
};

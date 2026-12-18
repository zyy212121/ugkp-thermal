template<class R,int N,int M,class TableReal,class Team=SerialWallTeam,bool AllowSst>
UGKWP_GAS_HD UGKWP_WALL_DEVICE_LEAF bool applyLayerNewtonUpdate(const WallInput<R,N,TableReal>& in,
 const WallModelConfig<R>& c,const LayerContext<R,N,AllowSst>& ctx,WallWorkspace<R,N,M>& w,
 R& norm,R& acceptedAlpha,const Team& team=Team{},int* sharedBudget=nullptr){
    const R previous=norm;R alpha=1,bestNorm=0,bestAlpha=0;acceptedAlpha=0;
    bool available=false;
    int localBudget=c.numerics.maximumLineSearchIterations>0?c.numerics.maximumLineSearchIterations:1;
    int& remaining=sharedBudget?*sharedBudget:localBudget;
    const bool checkStorage=!ctx.trialStorageComplete;
    auto candidateInput=in;candidateInput.diagnostics=nullptr;
    candidateInput.model.thermo.diagnostics=nullptr;


    for(int line=0;line<c.numerics.maximumLineSearchIterations&&remaining>0;++line){
        --remaining;
        bool feasible=true,repeated=line>0,unchanged=true;
        for(int i=team.rank();i<c.nodes;i+=team.size()){
            for(int j=0;j<N+4;++j){
                const R value=w.state[i][j]+alpha*w.delta[i][j];
                if(line>0&&sharedBudget&&value!=w.state[i][j])unchanged=false;
                if(repeated){
                    const R old=w.trial[i][j];
                    repeated=value==old && (value!=R(0) || std::signbit(value)==std::signbit(old));
                }
                w.trial[i][j]=value;
            }
            feasible=feasibleLayerComposition<R,N>(w.trial[i])&&feasible;
        }
        // An improving trial would already have returned. Identical coordinates
        // give the same feasibility and residual and consume one search attempt.
        if(line>0 && team.all(repeated)){
            if(sharedBudget&&team.all(unchanged))break;
            alpha*=c.numerics.lineSearchReduction;
            continue;
        }
        team.sync();R next=0;bool storageAvailable=true;
        const bool valid=allResidual(candidateInput,c,ctx,w.trial,w.y,w.residual,next,team,
            checkStorage?&in:nullptr,&storageAvailable,feasible,w.upper);
        if(!storageAvailable)return false;
        if(valid&&gasFinite(next)){
            if(next<previous){
                for(int i=team.rank();i<c.nodes;i+=team.size())for(int j=0;j<N+4;++j)w.state[i][j]=w.trial[i][j];
                team.sync();acceptedAlpha=alpha;norm=next;return true;
            }
            if(!sharedBudget&&(!available||next<bestNorm)){
                for(int i=team.rank();i<c.nodes;i+=team.size())for(int j=0;j<N+4;++j)w.lower[i][0][j]=w.trial[i][j];
                team.sync();bestNorm=next;bestAlpha=alpha;available=true;
            }
        }
        alpha*=c.numerics.lineSearchReduction;
    }



    if(available){
        // The best finite trial can round back to the accepted profile.
        // Report a zero step in that case so the caller can detect stagnation.
        bool unchanged=true;
        for(int i=team.rank();i<c.nodes;i+=team.size())for(int j=0;j<N+4;++j){
            const R original=w.state[i][j],candidate=w.lower[i][0][j];
            if(original!=candidate || (original==R(0) && std::signbit(original)!=std::signbit(candidate)))
                unchanged=false;
            w.state[i][j]=candidate;
        }
        team.sync();
        acceptedAlpha=team.all(unchanged)?R(0):bestAlpha;
    }
    return allResidual(in,c,ctx,w.state,w.y,w.residual,norm,team,
        static_cast<const WallInput<R,N,TableReal>*>(nullptr),nullptr,true,
        c.model==BoundaryLayerModel::EquilibriumOde&&c.nodes<team.size()&&!checkStorage?w.upper:nullptr);
}

#if defined(__CUDA_ARCH__)
template<int Active,class R,int N,int M>
__device__ __noinline__ bool solveWallColumns(WallWorkspace<R,N,M>& w,int nodes)
{
    constexpr unsigned mask=0xffffffffu;
    const int lane=threadIdx.x%wallWarpWidth;
    R column[Active]{};
    const auto gather=[&](int row,R* values){
        #pragma unroll
        for(int j=0;j<Active;++j)
            values[j]=lane<Active?w.diagonal[row][j][lane]
                :(lane<2*Active?w.upper[row][j][lane-Active]:w.delta[row][j]);
    };
    R ahead[Active];
    gather(0,ahead);
    for(int row=0;row<nodes;++row){
        R previous[Active];
        #pragma unroll
        for(int k=0;k<Active;++k)
            previous[k]=__shfl_sync(mask,column[k],lane<Active?Active+lane:2*Active);
        #pragma unroll
        for(int j=0;j<Active;++j){
            R correction=0;
            if(row>0){
                #pragma unroll
                for(int k=0;k<Active;++k)correction+=w.lower[row][j][k]*previous[k];
            }
            column[j]=(lane>=Active&&lane<2*Active)?ahead[j]:ahead[j]-correction;
        }
        if(row+1<nodes)gather(row+1,ahead);
        #pragma unroll
        for (int col=0;col<Active;++col)
        {
            R diag=__shfl_sync(mask,column[col],col);
            int pivot=col;
            #pragma unroll
            for (int i=col+1;i<Active;++i)
            {
                const R candidate=__shfl_sync(mask,column[i],col);
                if (abs(candidate)>abs(diag)) {diag=candidate;pivot=i;}
            }
            if (!gasFinite(diag)||abs(diag)<std::numeric_limits<R>::min()*R(100)) return false;
            R normalized=column[col];
            #pragma unroll
            for (int i=col+1;i<Active;++i)
                if (pivot==i) { normalized=column[i];column[i]=column[col]; }
            if (lane>col) normalized/=diag;
            column[col]=normalized;
            #pragma unroll
            for (int i=0;i<Active;++i)
            {
                if (i==col) continue;
                const R factor=__shfl_sync(mask,column[i],col);
                if (lane>col) column[i]-=factor*normalized;
            }
        }
        #pragma unroll
        for(int j=0;j<Active;++j){
            if(lane>=Active&&lane<2*Active)w.upper[row][j][lane-Active]=column[j];
            if(lane==2*Active)w.delta[row][j]=column[j];
        }
    }
    __syncwarp(mask);
    R solution=lane<Active?w.delta[nodes-1][lane]:R(0);
    int own=lane<Active?lane:0;
    R terms[Active],rhs;
    const auto readBack=[&](int row){
        rhs=w.delta[row][own];
        #pragma unroll
        for(int j=0;j<Active;++j)terms[j]=w.upper[row][own][j];
    };
    if(nodes>=2)readBack(nodes-2);
    for(int row=nodes-2;row>=0;--row){
        R sum=0;
        #pragma unroll
        for(int k=0;k<Active;++k){
            const R value=__shfl_sync(mask,solution,k);
            sum+=terms[k]*value;
        }
        if(lane<Active){
            solution=rhs-sum;
            w.delta[row][lane]=solution;
        }
        if(row>0)readBack(row-1);
    }
    __syncwarp(mask);
    return true;
}
#endif

template<class R,int B,class Team> UGKWP_GAS_HD inline bool eliminateBlockTeam(
 R (&a)[B][B],R (&upper)[B][B],R* rhs,int active,const Team& team){
    for(int col=0;col<active;++col){
        int pivot=col;
        for(int row=col+1;row<active;++row)
            if(abs(a[row][col])>abs(a[pivot][col]))pivot=row;
        if(!gasFinite(a[pivot][col])||abs(a[pivot][col])<std::numeric_limits<R>::min()*R(100))return false;
        team.sync();
        if(pivot!=col){
            for(int k=team.rank();k<active;k+=team.size()){
                R value=a[col][k];a[col][k]=a[pivot][k];a[pivot][k]=value;
                value=upper[col][k];upper[col][k]=upper[pivot][k];upper[pivot][k]=value;
            }
            if(team.leader()){R value=rhs[col];rhs[col]=rhs[pivot];rhs[pivot]=value;}
        }
        team.sync();
        const R diagonal=a[col][col];

        team.sync();
        for(int k=team.rank();k<active;k+=team.size()){
            if(k>col)a[col][k]/=diagonal;
            upper[col][k]/=diagonal;
        }
        if(team.leader())rhs[col]/=diagonal;
        team.sync();
        // The next pivots only read columns to the right. Leave this pivot
        // column intact so each independent output can read its row factor.
        const int outputs=active+1;
        for(int entry=team.rank();entry<active*outputs;entry+=team.size()){
            const int row=entry/outputs, k=entry%outputs;
            if(row==col)continue;
            const R factor=a[row][col];
            if(k==active)rhs[row]-=factor*rhs[col];
            else{
                if(k>col)a[row][k]-=factor*a[col][k];
                upper[row][k]-=factor*upper[col][k];
            }
        }
        team.sync();
    }
    return true;
}

template<class R,int N,int M,class Team> UGKWP_GAS_HD inline bool solveLayerNewtonSystem(
 const WallModelConfig<R>& c,WallWorkspace<R,N,M>& w,const Team& team){
    if constexpr(std::is_same<Team,SerialWallTeam>::value)return solveLayerNewtonSystem(c,w);
    else{
        constexpr int B=N+4;
        const int active=c.model==BoundaryLayerModel::EquilibriumOde&&!c.enableSst?N+2:B;
        bool solved=false;
#if defined(__CUDA_ARCH__)
        if constexpr(2*B+1<=wallWarpWidth){
            if(team.size()==wallWarpWidth){
                solved=active==B?solveWallColumns<B,R,N,M>(w,c.nodes):solveWallColumns<B-2,R,N,M>(w,c.nodes);
                if(!solved)return false;
            }
        }
#endif
        if(!solved){
            for(int i=0;i<c.nodes;++i){
                if(i>0){
                    const int columns = active + 1;
                    for (int entry = team.rank(); entry < active*columns; entry += team.size()) {
                        const int row = entry / columns;
                        const int column = entry % columns;
                        R correction = 0;
                        if (column == active) {
                            for (int k = 0; k < active; ++k)
                                correction += w.lower[i][row][k]*w.delta[i-1][k];
                            w.delta[i][row] -= correction;
                        } else {
                            for (int k = 0; k < active; ++k)
                                correction += w.lower[i][row][k]*w.upper[i-1][k][column];
                            w.diagonal[i][row][column] -= correction;
                        }
                    }
                }
                team.sync();
                if(!eliminateBlockTeam(w.diagonal[i],w.upper[i],w.delta[i],active,team))return false;
            }
            for(int i=c.nodes-2;i>=0;--i){
                for(int row=team.rank();row<active;row+=team.size()){
                    R sum=0;
                    for(int col=0;col<active;++col)sum+=w.upper[i][row][col]*w.delta[i+1][col];
                    w.delta[i][row]-=sum;
                }
                team.sync();
            }
        }
        for(int i=team.rank();i<c.nodes;i+=team.size()){
            R scale=1;
            for(int j=3;j<N+2;++j)scale=max(scale,abs(w.delta[i][j]));
            const R roundoff=R(16*N)*std::numeric_limits<R>::epsilon()*scale;
            for(int j=3;j<N+2;++j)
                if(w.state[i][j]==0&&w.delta[i][j]<0&&-w.delta[i][j]<=roundoff)w.delta[i][j]=0;
        }
        team.sync();return true;
    }
}

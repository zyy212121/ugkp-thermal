template<class R,int N> UGKWP_GAS_HD inline void copyJacobianFlux(const LayerFlux<R,N>& flux,R* values){
    for(int k=0;k<N;++k)values[k]=flux.species[k];
    values[N]=flux.momentum[0];values[N+1]=flux.momentum[1];
    values[N+2]=flux.energy;values[N+3]=flux.energyLow;
}

template<class R,int N,int M,class TableReal,bool AllowSst> UGKWP_GAS_HD UGKWP_WALL_DEVICE_LEAF bool assembleJacobianNode(
 const WallInput<R,N,TableReal>& in,const WallModelConfig<R>& c,const LayerContext<R,N,AllowSst>& ctx,
 WallWorkspace<R,N,M>& w,int j,int firstPass=0,int lastPass=N+4,bool sharedIntervals=false){
    constexpr int B=N+4;PerturbedLayerState<R,N> perturbed(w.state,j);
    CachedLayerRows<R,N,PerturbedLayerState<R,N>> cached(perturbed,j);
    if(sharedIntervals){
        for(int face=j-2;face<=j+1;face+=3){
            if(face<0||face+1>=c.nodes)continue;
            const int slot=face-cached.cache.first;
            R* saved=cached.fluxes[slot];
            for(int k=0;k<N+3;++k)saved[k]=w.trial[face][k];
            saved[N+5]=w.trial[face][N+3];
            cached.fluxStatus[slot]=1;
        }
    }
    auto derivativeInput=in;
    derivativeInput.diagnostics=nullptr;
    derivativeInput.model.thermo.diagnostics=nullptr;
    if(j==0&&in.suctionCapacity){
        const R slope=suctionResponse<true>(in,ctx,w.state[0]);
        derivativeInput.suctionCapacity=nullptr;
        derivativeInput.suctionDiffusiveLoss=ctx.mass-slope;
    }
    R sum=0;for(int k=3;k<N+2;++k)sum+=ctx.fraction(k-3,perturbed.row[k]);
    R donorMass=R(1)-sum;int donor=-1;
    for(int k=3;k<N+2;++k){
        const R y=ctx.fraction(k-3,perturbed.row[k]);
        if(y>donorMass){donorMass=y;donor=k;}
    }
    const bool algebraicSst=c.model==BoundaryLayerModel::EquilibriumOde&&!ctx.useSst(c);
    if(algebraicSst&&firstPass==0){w.diagonal[j][N+2][N+2]=R(1);w.diagonal[j][N+3][N+3]=R(1);}
    const int columns=algebraicSst?N+2:B;
    for(int pass=firstPass;pass<columns&&pass<lastPass;++pass){const int col=donor>=3?(pass==3?donor:(pass==donor?3:pass)):pass;
        const bool species=col>=3&&col<N+2,transfer=species&&donor>=3&&col!=donor;
        const R old=perturbed.row[col],oldDonor=transfer?perturbed.row[donor]:R(0);
        const R rootEpsilon=std::sqrt(std::numeric_limits<R>::epsilon());
        R variableScale=col==2?R(100):R(1);
        if(ctx.useSst(c)&&col==N+2)variableScale=std::sqrt(max(R(1),in.matching.k))*rootEpsilon;
        if(ctx.useSst(c)&&col==N+3)variableScale=rootEpsilon/std::sqrt(in.matching.omega);
        R h=rootEpsilon*max(abs(old),variableScale);
        if(species){h=min(h,donorMass/R(4));if(col==donor)h=-h;}
        bool valid=false;R rows[3][B]{};const int start=j>0?j-1:0,end=j+1<c.nodes?j+1:c.nodes-1;
        for(int attempt=0;attempt<2&&!valid;++attempt){
            perturbed.row[col]=old+h;
            if(transfer)perturbed.row[donor]=oldDonor-h;
            if(!ctx.trialStorageComplete
                &&!layerTrialStorageAvailable(in,in.temperature+ctx.temperatureCoordinate.offset(w.y[j],perturbed.row[2]),j))return false;
            cached.invalidate(j,algebraicSst&&col<2);valid=true;
            for(int i=start;i<=end;++i)
                if(!evaluateLayerRow(derivativeInput,c,ctx,cached,w.y,i,rows[i-start])){valid=false;break;}
            if(!valid){
                perturbed.row[col]=old;if(transfer)perturbed.row[donor]=oldDonor;
                h=species?h/R(2):-h;
            }
        }
        const R actualStep=perturbed.row[col]-old;
        const R donorStep=transfer?oldDonor-perturbed.row[donor]:R(0);
        perturbed.row[col]=old;if(transfer)perturbed.row[donor]=oldDonor;
        if(!valid)return false;
        if(actualStep==0)return wallFatal(in,ugkp::diagnostics::Code::ZeroDenominator,2418,actualStep,0,col);
        bool zeroSignal=ctx.useSst(c)&&col==N+2&&old!=R(0);
        if(zeroSignal)for(int i=start;i<=end;++i)
            if(rows[i-start][N+2]!=w.residual[i][N+2])zeroSignal=false;
        R opposite[3][B]{};R denominator=actualStep;
        if(zeroSignal){
            h=::cbrt(std::numeric_limits<R>::epsilon())
                *max(abs(old),std::sqrt(max(R(1),in.matching.k)));
            perturbed.row[col]=old+h;const R plusStep=perturbed.row[col]-old;
            cached.invalidate(j);bool resolved=true;
            for(int i=start;i<=end;++i)if(!evaluateLayerRow(derivativeInput,c,ctx,cached,w.y,i,rows[i-start])){resolved=false;break;}
            perturbed.row[col]=old-h;denominator=plusStep-(perturbed.row[col]-old);
            cached.invalidate(j);
            if(resolved)for(int i=start;i<=end;++i)if(!evaluateLayerRow(derivativeInput,c,ctx,cached,w.y,i,opposite[i-start])){resolved=false;break;}
            perturbed.row[col]=old;
            if(!resolved)return false;
        }
        for(int i=start;i<=end;++i)for(int row=0;row<B;++row){const R forward=(rows[i-start][row]-(zeroSignal?opposite[i-start][row]:w.residual[i][row]))/denominator;
            R derivative=forward;
            R* block=j<i?w.lower[i][row]:(j==i?w.diagonal[i][row]:w.upper[i][row]);
            if(transfer)derivative+=(donorStep/actualStep)*block[donor];
            block[col]=derivative;}
    }
    return true;
}

template<class R,int N,int M,class TableReal,class Team=SerialWallTeam,bool AllowSst>
UGKWP_GAS_HD inline bool newtonStep(const WallInput<R,N,TableReal>& in,
 const WallModelConfig<R>& c,const LayerContext<R,N,AllowSst>& ctx,WallWorkspace<R,N,M>& w,const Team& team=Team{},
 bool hasFluxes=false,bool suppliedRhs=false){
    constexpr int B=N+4;
    if(hasFluxes){
        for(int i=team.rank();i+1<c.nodes;i+=team.size()){
            LayerFlux<R,N> flux;
            loadIntervalFlux(w.upper[i],flux);
            copyJacobianFlux(flux,w.trial[i]);
        }
        team.sync();
    }
    if(!suppliedRhs)for(int entry=team.rank();entry<c.nodes*B;entry+=team.size())
        w.delta[entry/B][entry%B]=-w.residual[entry/B][entry%B];
    for(int entry=team.rank();entry<B*B;entry+=team.size())
        w.upper[c.nodes-1][entry/B][entry%B]=R(0);
    team.sync();bool valid=true;
    if constexpr(std::is_same<Team,SerialWallTeam>::value){
        for(int j=0;j<c.nodes;++j)if(!assembleJacobianNode(in,c,ctx,w,j)){valid=false;break;}
        if(!team.all(valid))return false;
    }else if(c.nodes>=team.size()){
        for(int j=team.rank();j<c.nodes;j+=team.size())
            if(!assembleJacobianNode(in,c,ctx,w,j)){valid=false;break;}
        if(!team.all(valid))return false;
    }else{
        const int columns=c.model==BoundaryLayerModel::EquilibriumOde&&!ctx.useSst(c)?N+2:B;
        bool share=hasFluxes;
        if(!share&&!ctx.useSst(c)){
            const int face=team.rank();
            if(face+1<c.nodes){
                auto base=in;
                base.diagnostics=nullptr;
                base.model.thermo.diagnostics=nullptr;
                LayerFlux<R,N> flux;
                valid=intervalFlux(base,c,ctx,w.state[face],w.state[face+1],w.y[face],w.y[face+1],flux);
                if(valid)copyJacobianFlux(flux,w.trial[face]);
            }
            team.sync();
            share=team.all(valid);
            valid=true;
        }
        const int first=columns<4?columns:4;
        for(int stage=0;stage<2;++stage){
            const int begin=stage?first:0,width=stage?columns-first:first;
            for(int job=team.rank();job<c.nodes*width;job+=team.size()){
                const int node=job/width,pass=begin+job%width;
                if(!assembleJacobianNode(in,c,ctx,w,node,pass,pass+1,share)){valid=false;break;}
            }
            if(!team.all(valid))return false;
        }
    }
    return solveLayerNewtonSystem(c,ctx,w,team);
}

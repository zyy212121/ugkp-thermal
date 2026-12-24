template<class R,int N,int M,class TableReal,class Team=SerialWallTeam,bool AllowSst>
UGKWP_GAS_HD inline bool allResidual(const WallInput<R,N,TableReal>& in,
 const WallModelConfig<R>& c,const LayerContext<R,N,AllowSst>& ctx,const R (&x)[M][N+4],const R* y,
 R (&f)[M][N+4],R& norm,const Team& team=Team{},
 const WallInput<R,N,TableReal>* storageOwner=nullptr,bool* storageAvailable=nullptr,bool initialValid=true,R (*intervals)[N+4][N+4]=nullptr){
    if(storageAvailable)*storageAvailable=true;


    const bool reuseFlux=intervals&&!storageOwner&&((!in.diagnostics&&!in.model.thermo.diagnostics)
        ||c.model==BoundaryLayerModel::EquilibriumOde);
    if(reuseFlux){
        if(!team.all(initialValid))return false;
        bool valid=true;
        for(int i=team.rank();i<c.nodes-1;i+=team.size()){
            LayerFlux<R,N> flux;
            auto interval=in;interval.diagnosticNode=i;
            if(!intervalFlux(interval,c,ctx,x[i],x[i+1],y[i],y[i+1],flux)){valid=false;break;}
            storeIntervalFlux(flux,intervals[i]);
        }
        if(!team.all(valid))return false;
    }
    const auto* cached=reuseFlux?intervals:nullptr;
    auto rowInput=in;
    auto speciesBalanceNorm=[&](R value){
        // The sum of the N-1 finite-volume rows telescopes to the
        // matching flux minus wall flux and integrated chemical source.
        // Enforce this published balance in addition to each scaled row.
        if(!in.suctionCapacity&&in.model.mode!=GasMode::MixtureChemistry)return value;
        R dependent=0;
        for(int j=0;j<N-1;++j){
            R sum=0;
            for(int i=team.rank();i<c.nodes-1;i+=team.size())sum+=f[i][3+j];
            const R balance=team.sum(sum)*ctx.scale[3+j];
            value=max(value,abs(balance));
            dependent-=balance;
        }
        return max(value,abs(dependent));
    };
    if(std::is_same<Team,SerialWallTeam>::value){
        if(!initialValid)return false;
        norm=0;for(int i=0;i<c.nodes;++i){
            if(storageOwner&&!layerTrialRowStorageAvailable(*storageOwner,c,x,i,ctx,y)){if(storageAvailable)*storageAvailable=false;return false;}
            if(!evaluateLayerRow(rowInput,c,ctx,x,y,i,f[i],cached))return false;
            for(int j=0;j<N+4;++j)norm=max(norm,abs(f[i][j]));}
        norm=speciesBalanceNorm(norm);
        return true;
    }
    bool valid=initialValid,storageValid=true;
    bool finiteRows=true;
    R localNorm=R(0);
    for(int i=team.rank();valid&&i<c.nodes;i+=team.size()){
        if(storageOwner&&!layerTrialRowStorageAvailable(*storageOwner,c,x,i,ctx,y)){storageValid=false;valid=false;break;}
        if(!evaluateLayerRow(rowInput,c,ctx,x,y,i,f[i],cached)){valid=false;break;}
        for(int j=0;j<N+4;++j) {
            const R value=abs(f[i][j]);
            finiteRows=finiteRows&&gasFinite(value);
            localNorm=max(localNorm,value);
        }
    }
    if(!team.all(valid)){


        if(storageAvailable&&storageOwner)*storageAvailable=team.all(storageValid);
        return false;
    }

    if(team.all(finiteRows)) {
        norm=speciesBalanceNorm(team.maximum(localNorm));
        if(norm>R(0))return true;
    }
    if(team.leader()){norm=0;for(int i=0;i<c.nodes;++i)
        for(int j=0;j<N+4;++j)norm=max(norm,abs(f[i][j]));}
    norm=team.broadcast(norm);return true;
}

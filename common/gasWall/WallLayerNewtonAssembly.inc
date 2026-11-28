template<class R,int N,int M,class TableReal,class Team=SerialWallTeam>
UGKWP_GAS_HD inline bool newtonStep(const WallInput<R,N,TableReal>& in,
 const WallModelConfig<R>& c,const LayerContext<R,N>& ctx,WallWorkspace<R,N,M>& w,const Team& team=Team{}){
    constexpr int B=N+4;
    for(int entry=team.rank();entry<c.nodes*B*B;entry+=team.size()) {
        const int column=entry%B;
        const int row=(entry/B)%B;
        const int node=entry/(B*B);
        if(column==0) w.delta[node][row]=-w.residual[node][row];
        w.lower[node][row][column]=w.diagonal[node][row][column]=w.upper[node][row][column]=R(0);
    }
    team.sync();bool valid=true;
    if constexpr(std::is_same<Team,SerialWallTeam>::value){
        for(int j=0;j<c.nodes;++j)if(!assembleJacobianNode(in,c,ctx,w,j)){valid=false;break;}
        if(!team.all(valid))return false;
    }else if(c.nodes>=team.size()){


        for(int j=team.rank();j<c.nodes;j+=team.size())
            if(!assembleJacobianNode(in,c,ctx,w,j)){valid=false;break;}
        if(!team.all(valid))return false;
    }else{
        const int columns=c.model==BoundaryLayerModel::EquilibriumOde&&!c.enableSst?N+2:B;



        const int first=columns<4?columns:4;
        for(int stage=0;stage<2;++stage){
            const int begin=stage?first:0,width=stage?columns-first:first;
            for(int job=team.rank();job<c.nodes*width;job+=team.size()){
                const int node=job/width,pass=begin+job%width;
                if(!assembleJacobianNode(in,c,ctx,w,node,pass,pass+1)){valid=false;break;}
            }
            if(!team.all(valid))return false;
        }
    }

    return solveLayerNewtonSystem(c,w,team);
}

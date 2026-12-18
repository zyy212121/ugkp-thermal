template<class R,int N,class TableReal,class Rows,bool AllowSst>
UGKWP_GAS_HD inline bool layerRow(const WallInput<R,N,TableReal>& input,
    const WallModelConfig<R>& config,const LayerContext<R,N,AllowSst>& context,
    const Rows& state,const R* heights,int node,R* residual,
    const R (*fluxes)[N+4][N+4]=nullptr) {
    auto rowInput=input;
    return evaluateLayerRow(rowInput,config,context,state,heights,node,residual,fluxes);
}

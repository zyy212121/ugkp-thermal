// Property evaluation and relaxation for native solid temperature fields.
__global__ void aitkenRelaxation(int n,const GpuReal* residual,const GpuReal* previous,bool havePrevious,
    GpuReal relaxation,GpuReal minimum,GpuReal maximum,GpuReal small,GpuReal* result,const SolidThermalIteration* iteration=nullptr,
    const GpuReal* low=nullptr,const GpuReal* previousLow=nullptr){
    if(blockIdx.x)return;
    if(iteration){havePrevious=iteration->iteration>1;relaxation=iteration->relaxation;}
    if(!havePrevious){if(!threadIdx.x)*result=relaxation;return;}
    extern __shared__ GpuReal aitkenScratch[]; auto* products=aitkenScratch; auto* squares=products+blockDim.x;
    GpuReal numerator=0,denominator=0;

    for(int first=0;first<n;first+=blockDim.x){
        const int i=first+threadIdx.x;
        if(i<n){const CompensatedValue<GpuReal> r{residual[i],low?low[i]:GpuReal(0)};
            const CompensatedValue<GpuReal> old{previous[i],previousLow?previousLow[i]:GpuReal(0)};
            const GpuReal difference=r.minus(old).high;
            CompensatedValue<GpuReal> product;product.addProduct(difference,old);
            products[threadIdx.x]=product.high;squares[threadIdx.x]=difference*difference;}
        __syncthreads();
        if(!threadIdx.x)for(int j=0;j<blockDim.x&&first+j<n;++j){numerator+=products[j];denominator+=squares[j];}
        __syncthreads();
    }
    if(threadIdx.x)return;
    GpuReal candidate=relaxation;
    if(std::isfinite(denominator)&&denominator>small){
        const GpuReal value=-relaxation*numerator/denominator;
        if(std::isfinite(value))candidate=value;
    }
    candidate=candidate<minimum?minimum:candidate;
    *result=candidate<maximum?candidate:maximum;
}

__global__ void evaluateResidentProperties(int cells,int boundary,unsigned fields,bool cellsFirst,
    const NativeCaloricTable* tables,const GpuReal* knots,int knotsCount,const GpuReal* anchors,
    const GpuReal* temperature,const GpuReal* previous,const ThermalPropertyQuery* boundaryQueries,ThermalPropertyResult* results,
    const GpuReal* boundaryTemperature,const int* boundarySources,
    const GpuReal* initialBoundary=nullptr,const SolidThermalIteration* iteration=nullptr,
    const GpuReal* offsets=nullptr,const GpuReal* initialOffsets=nullptr,const GpuReal* previousOffsets=nullptr,GpuReal* storage=nullptr,
    const GpuReal* offsetLow=nullptr,const GpuReal* previousLow=nullptr,
    FixedGradientBoundary prescribed={},const GpuReal* cellRemainder=nullptr){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=cells+boundary)return;
    const int cell=cellsFirst?i:i-boundary;ThermalPropertyQuery query;
    if(cell>=0&&cell<cells&&offsets){
        results[i]=thermalIncrementProperties(tables,knots,knotsCount,anchors[cell],initialOffsets[cell],offsets[cell],
            previousOffsets?previousOffsets[cell]:offsets[cell],storage?fields|ThermalEnergy:fields,
            offsetLow?offsetLow[cell]:GpuReal(0),previousLow?previousLow[cell]:GpuReal(0));
        if(storage)storage[cell]=results[i].energy;
        return;
    }
    if(cell>=0&&cell<cells)query={temperature[cell],anchors[cell],fields,previous?previous[cell]:0};
    else{const int index=cellsFirst?i-cells:i;query=boundaryQueries[index];
        if(boundarySources){
            const int source=boundarySources[index];
            if(auto* wall=prescribed.face(source<0?-1-source:(cellsFirst?index:-1))){
                if(!cellsFirst && source<0 && prescribed.published && wall->temperature.high<0
                    && (query.fields&ThermalConductivity) && recoverCoolingSurface(tables[2],*wall))
                    prescribed.published[-1-source]=wall->temperature.high;
                const auto t=source<0?wall->temperature:CompensatedValue<GpuReal>{
                    temperature[source],cellRemainder?cellRemainder[source]:GpuReal(0)};
                query.trial=t.high;
                if(cellsFirst)query.anchor=query.trial;
                const unsigned requested=query.fields;query.fields&=~ThermalConductivity;
                auto result=thermalProperties(tables,knots,knotsCount,query);
                if(requested&ThermalConductivity){
                    int segment=-1;
                    auto k=lookupSolidProperty(tables[2],t,2,result.status,&segment);
                    if(cellsFirst && source<0 && iteration && iteration->iteration>1
                        && result.status.error==ThermalPropertyError::None)
                        k=predictGradientConductivity(tables[2],segment,*wall,k);
                    wall->conductivity=k;
                    result.conductivity=wall->conductivity.high;
                }
                results[i]=result;return;
            }
        }
        if(boundaryTemperature&&boundarySources){const int source=boundarySources[index];
            const GpuReal* boundary=iteration&&iteration->iteration==1?initialBoundary:boundaryTemperature;
            query.trial=source>=0?temperature[source]:boundary[-1-source];if(cellsFirst)query.anchor=query.trial;}}
    results[i]=thermalProperties(tables,knots,knotsCount,query);
}

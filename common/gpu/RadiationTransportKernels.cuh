#pragma once


template<bool coarse> __device__ RadiationReal angularValue(const RadiationReal* x,int cells,int angle,int cell){
 return x[coarse?std::size_t(cell):std::size_t(angle)*cells+cell];
}
template<bool coarse> __device__ RadiationReal domHomogeneousIncoming(Geometry g,Fields f,const RadiationReal* x,int angle,int face){
 const int cell=g.boundaryOwner[face];RadiationReal value=0;
 if(g.boundaryType[face]==RadiationBoundary::Specular){const int row=angle*g.boundary+face;for(int e=g.reflectionOffsets[row];e<g.reflectionOffsets[row+1];++e)value+=g.reflectionWeights[e]*angularValue<coarse>(x,g.cells,g.reflectionDonors[e],cell);}
 else if(g.boundaryType[face]==RadiationBoundary::Diffuse){for(int a=0;a<g.directions;++a){RadiationReal mu=g.cosine[a*g.boundary+face];if(mu>0)value+=g.weights[a]*mu*angularValue<coarse>(x,g.cells,a,cell);}value*=(1-f.emissivity[face])/g.denominator[face];}
 return value;
}
// Evaluate the same published probabilities in the Krylov operator and in its true residual.
template<class Intensity>
__device__ MiePhaseScale scatteringMean(Geometry g,Fields f,int angle,int cell,const Intensity& intensity){
    MiePhaseScale mean{};
    if(f.phasePairs){
        const auto* row=f.phasePairs+std::size_t(angle)*g.directions*g.cells+cell;
        for(int a=0;a<g.directions;++a)
            mean.add(row[std::size_t(a)*g.cells].times(intensity(a)));
        return mean;
    }
    const auto diameter=mieLogBracket(f.table.diameter,f.table.diameters,f.query[cell].diameter);
    const auto temperature=mieLinearBracket(f.table.temperature,f.table.temperatures,f.query[cell].temperature);
    const auto* scaling=f.scaling+std::size_t(cell)*g.directions;
    for(int a=0;a<g.directions;++a){
        const auto probability=mieDetail::phaseProbability(f.table,diameter,temperature,g.weights,
            f.phaseBrackets,scaling,g.directions,angle,a);
        mean.add(probability.times(intensity(a)));
    }
    return mean;
}
template<bool coarse> __global__ void domApply(Geometry g,Fields f,const OrderedUpwindDevice* matrices,const RadiationReal* x,RadiationReal* y,
    const RadiationReal* input=nullptr,const MiePhaseScale* phaseRowSums=nullptr){
 const std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(row>=std::size_t(g.cells)*g.directions)return;
 const int angle=row/g.cells,cell=row%g.cells;const auto m=matrices[angle];const RadiationReal* xa=coarse?x:x+std::size_t(angle)*g.cells;
 RadiationReal value=g.transportDiagonal[row]*xa[cell];
 for(int j=m.offsets[cell];j<m.offsets[cell+1];++j){int e=m.residualOrder[j];RadiationReal v=m.flux[e]*xa[m.neighbour[e]];if(m.subtract[e])value+=v;else value-=v;}
 for(int j=g.boundaryOffsets[cell];j<g.boundaryOffsets[cell+1];++j){int face=g.boundaryCells[j];RadiationReal flux=g.boundaryFlux[angle*g.boundary+face];if(flux<0)value+=flux*domHomogeneousIncoming<coarse>(g,f,x,angle,face);}
 const auto intensity=[&](int a){return angularValue<coarse>(x,g.cells,a,cell);};
 RadiationReal G=0;
 for(int a=0;a<g.directions;++a)G+=g.weights[a]*intensity(a);
 MiePhaseScale mean{};
 if(f.scattering[cell]!=0){
    if constexpr(coarse)mean=phaseRowSums[std::size_t(cell)*g.directions+angle].times(x[cell]);
    else mean=scatteringMean(g,f,angle,cell,intensity);
 }
 RadiationReal feedback=f.thermal&&f.thermal->linearizedEmission&&f.thermal->thermalFeedback?f.thermal->thermalFeedback[cell]:0;
 const RadiationReal angularDifference=(xa[cell]-mean.high)-mean.low;
 const RadiationReal applied=value+g.volume[cell]*(f.scattering[cell]*angularDifference
    +f.absorption[cell]*(xa[cell]-feedback*G/fourPi));
 y[row]=coarse?input[row]-applied:applied;
}

// Published intensities retain the roundoff of Krylov corrections. Evaluate
// b-AI before rounding the residual, including angular and boundary coupling.
using AngularValue = CompensatedValue<RadiationReal>;
using AngularField = CompensatedField<RadiationReal>;

__device__ AngularValue incidentMoment(Geometry g,AngularField field,int cell){
    AngularValue sum{};
    for(int a=0;a<g.directions;++a)sum.addProduct(g.weights[a],field.get(a*g.cells+cell));
    return sum;
}

__device__ AngularValue boundaryIncidentMoment(Geometry g,AngularField field,int face){
    AngularValue sum{};
    const int cell=g.boundaryOwner[face];
    for(int a=0;a<g.directions;++a){
        const auto cosine=g.cosine[a*g.boundary+face];
        if(cosine>0)sum.addProduct(g.weights[a],field.get(a*g.cells+cell).times(cosine));
    }
    return sum;
}

__device__ AngularValue boundaryReflection(Geometry g,Fields f,AngularField field,int angle,int face){
    AngularValue value{};
    if(g.boundaryType[face]==RadiationBoundary::Specular){
        const int row=angle*g.boundary+face,cell=g.boundaryOwner[face];
        for(int e=g.reflectionOffsets[row];e<g.reflectionOffsets[row+1];++e)
            value.addProduct(g.reflectionWeights[e],field.get(g.reflectionDonors[e]*g.cells+cell));
    }else if(g.boundaryType[face]==RadiationBoundary::Diffuse){
        value=boundaryIncidentMoment(g,field,face).dividedBy({g.denominator[face],0})
            .times(AngularValue{1,0}.shifted(-f.emissivity[face]));
    }
    return value;
}

__device__ AngularValue boundaryEmission(Geometry g,Fields f,int face){
    switch(g.boundaryType[face]){
    case RadiationBoundary::Diffuse:return AngularValue{f.wallBlack[face],0}.times(f.emissivity[face]);
    case RadiationBoundary::Black:return {f.wallBlack[face],0};
    case RadiationBoundary::Fixed:return {g.fixed[face],0};
    default:return {};
    }
}

__global__ void prepareIncidentMoment(Geometry g,Fields f,AngularField field,AngularField anchor,
    const SourceReport* progress,const RadiationFgmres::Report* linear,AngularValue* moment){
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=g.cells || !f.thermal || !f.thermal->linearizedEmission || !f.thermal->thermalFeedback)return;
    const bool anchored=progress->materialUpdated || progress->correctPublishedResidual;
    if(progress->iterations>1 && !progress->useSolvedGuess && !linear->residualChecks &&
        anchored && std::isfinite(f.thermal->thermalFeedback[cell]))return;
    auto value=incidentMoment(g,field,cell);
    if(anchored)value=value.minus(incidentMoment(g,anchor,cell));
    moment[cell]=value;
}

struct PublishedTransportResidual {
    AngularValue* moment;
    RadiationReal* defect;
    RadiationReal* linearScale;
};

template<bool Physical>
__global__ void transportDefect(Geometry g,Fields f,const OrderedUpwindDevice* matrices,
    AngularField field,int firstAngle,int rows,RadiationReal* defect,RadiationReal* scale,
    const SourceReport* progress,PublishedTransportResidual published,
    const RadiationFgmres::Report* linear){
    const int local=blockIdx.x*blockDim.x+threadIdx.x;
    if(local>=rows)return;
    const int angle=firstAngle+local/g.cells,cell=local%g.cells,row=angle*g.cells+cell;
    if constexpr(!Physical){
        if(progress->iterations>1 && !progress->useSolvedGuess && linear->residualChecks==0){
            const bool feedback=f.thermal && f.thermal->linearizedEmission && f.thermal->thermalFeedback;
            const bool anchored=progress->materialUpdated || progress->correctPublishedResidual;
            if(!feedback || (anchored && std::isfinite(f.thermal->thermalFeedback[cell]))){
                defect[local]=published.defect[row];
                scale[local]=published.linearScale[row];
                return;
            }
        }
    }
    const auto matrix=matrices[angle];
    const auto self=field.get(row);
    auto diagonalTerm=self.times(g.transportDiagonal[row]);
    auto attenuation=self.times(f.absorption[cell]);
    attenuation.addProduct(f.scattering[cell],self);
    diagonalTerm.addProduct(g.volume[cell],attenuation);
    auto streamed=diagonalTerm;
    for(int j=matrix.offsets[cell];j<matrix.offsets[cell+1];++j){
        const int e=matrix.residualOrder[j];
        streamed.addProduct(matrix.subtract[e]?matrix.flux[e]:-matrix.flux[e],
            field.get(angle*g.cells+matrix.neighbour[e]));
    }
    AngularValue source{},imposed{};
    for(int j=g.boundaryOffsets[cell];j<g.boundaryOffsets[cell+1];++j){
        const int face=g.boundaryCells[j];const auto flux=g.boundaryFlux[angle*g.boundary+face];
        if(flux<0){
            imposed.addProduct(-flux,boundaryEmission(g,f,face));
            source.addProduct(-flux,boundaryReflection(g,f,field,angle,face));
        }
    }
    if(f.scattering[cell]!=0){
        const auto mean=scatteringMean(g,f,angle,cell,[&](int a){return field.get(a*g.cells+cell);});
        source.addProduct(g.volume[cell],mean.times(f.scattering[cell]));
    }
    AngularValue emission{f.emission[cell],0};
    if constexpr(!Physical){
        if(f.thermal&&f.thermal->linearizedEmission&&f.thermal->thermalFeedback){
            const auto G=published.moment[cell];
            if(!progress->materialUpdated && !progress->correctPublishedResidual)emission={f.thermal->linearizedEmission[cell],0};
            const auto feedback=G.times(f.thermal->thermalFeedback[cell]).dividedBy({fourPi,0});
            source.addProduct(g.volume[cell],feedback.times(f.absorption[cell]));
        }
    }
    imposed.addProduct(g.volume[cell],emission.times(f.absorption[cell]));
    source.add(imposed);
    const auto residual=source.minus(streamed);
    defect[local]=residual.high;
    const auto linearScale=fmax(fabs(imposed.high),fabs(imposed.minus(residual).high));
    if constexpr(Physical){
        scale[local]=fmax(fabs(diagonalTerm.high),fabs(source.high));
        published.defect[row]=residual.high;
        published.linearScale[row]=linearScale;
    }else scale[local]=linearScale;
}

__global__ void domRestrict(Geometry g,const RadiationReal* input,RadiationReal* scalar){
 const int cell=blockIdx.x*blockDim.x+threadIdx.x;if(cell>=g.cells)return;RadiationReal sum=0,weight=0;for(int a=0;a<g.directions;++a){sum+=g.weights[a]*input[std::size_t(a)*g.cells+cell];weight+=g.weights[a];}scalar[cell]=sum/weight;
}
__global__ void domAddCorrection(Geometry g,const RadiationReal* scalar,const RadiationReal* sweep,RadiationReal* angular){
 const std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(row<std::size_t(g.cells)*g.directions)angular[row]=scalar[row%g.cells]+sweep[row];
}
__global__ void prepareDomSweepDiagonal(Geometry g,Fields f,RadiationReal* diagonal){
    const auto row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(row>=std::size_t(g.cells)*g.directions)return;
    const int cell=int(row%g.cells),angle=int(row/g.cells);
    const auto scattering=f.scattering[cell],absorption=f.absorption[cell];
    const auto original=g.transportDiagonal[row]+(absorption+scattering)*g.volume[cell];
    auto value=original;
    if(scattering>0){
        MiePhaseScale self{};
        if(f.phasePairs)self=f.phasePairs[(std::size_t(angle)*g.directions+angle)*g.cells+cell];
        else{
            const auto d=mieLogBracket(f.table.diameter,f.table.diameters,f.query[cell].diameter);
            const auto t=mieLinearBracket(f.table.temperature,f.table.temperatures,f.query[cell].temperature);
            const auto* scales=f.scaling+std::size_t(cell)*g.directions;
            self=mieDetail::phaseProbability(f.table,d,t,g.weights,f.phaseBrackets,
                scales,g.directions,angle,angle);
        }
        const auto outgoing=MiePhaseScale{1,0}.minus(self).high;
        const auto reduced=g.transportDiagonal[row]+(absorption+scattering*outgoing)*g.volume[cell];
        if(outgoing>=0 && outgoing<=1 && reduced>radiationEpsilon*original && std::isfinite(reduced))value=reduced;
    }
    diagonal[row]=value;
}

__device__ void domSweepCell(int cell,OrderedUpwindDevice matrix,Geometry g,Fields f,int angle,const RadiationReal* rhs,RadiationReal* solution){
 RadiationReal value=rhs[cell];
 for(int j=matrix.offsets[cell];j<matrix.offsets[cell+1];++j){int neighbour=matrix.neighbour[j];if(matrix.allUpstreamReady||neighbour<cell){RadiationReal v=matrix.flux[j]*solution[neighbour];if(matrix.subtract[j])value-=v;else value+=v;}}
 const RadiationReal diagonal=f.sweepDiagonal[std::size_t(angle)*g.cells+cell];
 solution[cell]=diagonal!=0?value/diagonal:RadiationReal(0);
}
struct DomSweepLevels {
    const int* offsets;
    int count,maximumWidth;
};
__global__ void domSweepNarrowDirections(Geometry g,Fields f,const OrderedUpwindDevice* matrices,
    const DomSweepLevels* levels,const RadiationReal* rhs,RadiationReal* solution){
    const int angle=blockIdx.x;
    const auto plan=levels[angle];
    if(plan.maximumWidth>int(blockDim.x))return;
    const auto matrix=matrices[angle];
    const auto offset=std::size_t(angle)*g.cells;
    int start=0;
    for(int k=0;k<plan.count;++k){
        const int end=plan.offsets[k+1];
        if(int(threadIdx.x)<end-start)
            domSweepCell(matrix.levelCells[start+threadIdx.x],matrix,g,f,angle,rhs+offset,solution+offset);
        __syncthreads();
        start=end;
    }
}
__global__ void domSweepLevel(int begin,int end,OrderedUpwindDevice matrix,Geometry g,Fields f,int angle,const RadiationReal* rhs,RadiationReal* solution){
 int row=begin+blockIdx.x*blockDim.x+threadIdx.x;if(row>=end)return;domSweepCell(matrix.levelCells[row],matrix,g,f,angle,rhs,solution);
}
__global__ void domSweepNarrowLevels(int firstLevel,int endLevel,const int* levelOffsets,OrderedUpwindDevice matrix,Geometry g,Fields f,int angle,const RadiationReal* rhs,RadiationReal* solution){
 for(int level=firstLevel;level<endLevel;++level){
  for(int row=levelOffsets[level]+threadIdx.x;row<levelOffsets[level+1];row+=blockDim.x)domSweepCell(matrix.levelCells[row],matrix,g,f,angle,rhs,solution);
  __syncthreads();
 }
}
__global__ void domLowFace(Geometry g,RadiationReal* upper,RadiationReal* lower){
 int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=g.faces)return;RadiationReal sum=0,weight=0;for(int a=0;a<g.directions;++a){sum+=g.weights[a]*fabs(g.internalFlux[a*g.faces+face]);weight+=g.weights[a];}upper[face]=lower[face]=-sum/(2*weight);
}
__global__ void domLowRows(Geometry g,Fields f,const int* cellOffsets,const int* cellFaces,const RadiationReal* upper,RadiationReal* diag,SourceReport* report){
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=g.cells)return;
    const auto feedback=f.thermal&&f.thermal->linearizedEmission&&f.thermal->thermalFeedback?f.thermal->thermalFeedback[cell]:0;
    RadiationReal value=f.absorption[cell]*(1-feedback)*g.volume[cell];
    for(int j=cellOffsets[cell];j<cellOffsets[cell+1];++j){
        const int face=cellFaces[j];
        if(face>=0&&face<g.faces)value-=upper[face];
    }
    if(report->lowReady && (!(value>0) || !std::isfinite(value) || diag[cell]!=value))
        atomicExch(&report->refreshLow,1);
    diag[cell]=value;
}
__global__ void domLowBoundary(Geometry g,Fields f,RadiationReal* bdiag){
 int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=g.boundary)return;RadiationReal sum=0,weight=0;for(int a=0;a<g.directions;++a){RadiationReal flux=g.boundaryFlux[a*g.boundary+face];if(flux>0)sum+=g.weights[a]*flux;weight+=g.weights[a];}auto type=g.boundaryType[face];RadiationReal factor=type==RadiationBoundary::Specular?0:type==RadiationBoundary::Diffuse?f.emissivity[face]:1;bdiag[face]=factor*sum/weight;
}

// CUDA face operators shared by both native precisions.
__global__ void prescribeEnergyGradient(int nb,const int* selected,const GpuReal* energy,const GpuReal* area,
    const GpuReal* conductivity,GpuReal interval,GpuReal* gradientBoundary,GpuReal* valueBoundary,
    GpuReal* normalBoundary,const GpuReal* valueDelta,const double* deviceInterval=nullptr,
    GpuReal* applied=nullptr,FixedGradientBoundary boundary={}){
    const int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=nb||!selected[b])return;
    if(deviceInterval)interval=static_cast<GpuReal>(*deviceInterval);
    FixedGradientFace scalarState;
    auto* wall=boundary.face(b);
    if(!wall){scalarState.conductivity={conductivity[b],0};wall=&scalarState;}
    wall->prescribe(energy[b],area[b],interval);
    if(applied)applied[b]=wall->appliedConductivity.high;
    gradientBoundary[b]=wall->gradient.high;
    if(valueBoundary){
        wall->temperatureJump=wall->gradient.dividedBy({valueDelta[b],0});
        valueBoundary[b]=wall->temperatureJump.high;normalBoundary[b]=wall->gradient.high;
    }
}
__global__ void residentTemperatureFaces(int nf,int ni,const int* owner,const int* neighbour,
    const GpuReal* temperature,const GpuReal* weight,const int* boundaryNeighbour,
    const GpuReal* valueInternal,const GpuReal* valueBoundary,const GpuReal* jump,GpuReal* faceTemperature,GpuReal origin=0,const GpuReal* anchors=nullptr,const GpuReal* low=nullptr,
    FixedGradientBoundary boundary={},const GpuReal* cellRemainder=nullptr,bool publish=false,
    const thermalCoordinate::BoundaryRemainder* coefficients=nullptr){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
    if(auto* wall=boundary.face(f-ni)){
        const int b=f-ni,cell=owner[f];
        const thermalCoordinate::Field field{temperature,low?low:cellRemainder,anchors,origin};
        const GpuReal weightOwn=(anchors||low)?valueInternal[b]-1:valueInternal[b];
        const auto value=wall->faceValue(field.absolute(cell),weightOwn);
        faceTemperature[f]=value.high;
        if(publish)wall->publish(value);
        return;
    }
    if(anchors||low){
        const thermalCoordinate::Field field{temperature,low,anchors,origin};
        const int cell=owner[f];
        const int other=f<ni?neighbour[f]:boundaryNeighbour[f-ni];
        if(other>=0){
            const auto difference=field.difference(other,cell);
            const GpuReal jumpValue=f<ni?0:jump[f-ni];
            faceTemperature[f]=thermalLinearInterpolation(GpuReal(0),difference.shifted(-jumpValue).high,weight[f],f>=ni);
        }else{
            const int b=f-ni;
            const auto tail=coefficients?coefficients[b].value:thermalCoordinate::AffineRemainder{};
            faceTemperature[f]=field.affine(cell,valueInternal[b],valueBoundary[b],tail,-1).high;
        }
        return;
    }
    const GpuReal own=temperature[owner[f]];
    if(f<ni)faceTemperature[f]=thermalLinearInterpolation(own,temperature[neighbour[f]],weight[f],0);
    else{const int b=f-ni,other=boundaryNeighbour[b];
        faceTemperature[f]=other>=0?thermalLinearInterpolation(own,temperature[other]-jump[b],weight[f],1)
            :thermalCoordinate::faceValue(valueInternal[b],own,valueBoundary[b],origin);}
}
__global__ void residentNormalCorrection(int nf,int ni,const int* owner,const int* neighbour,
    const GpuReal* temperature,const ThermalVector* gradient,const GpuReal* weight,const ThermalVector* area,
    const GpuReal* magnitude,const ThermalVector* direction,const int* boundaryNeighbour,
    const GpuReal* normalInternal,const GpuReal* normalBoundary,const ThermalVector* transform,GpuReal* correction,
    GpuReal origin=0,const GpuReal* anchors=nullptr,const GpuReal* low=nullptr,
    const thermalCoordinate::BoundaryRemainder* coefficients=nullptr,FixedGradientBoundary prescribed={}){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
    const int c=owner[f];const auto a=gradient[c];ThermalVector face;
    if(f<ni){const auto b=gradient[neighbour[f]];face={thermalLinearInterpolation(a.x,b.x,weight[f],0),
        thermalLinearInterpolation(a.y,b.y,weight[f],0),thermalLinearInterpolation(a.z,b.z,weight[f],0)};}
    else{const int b=f-ni,other=boundaryNeighbour[b];
        if(other>=0){const auto v=gradient[other];const auto x=transform[3*b],y=transform[3*b+1],z=transform[3*b+2];
            const ThermalVector adjacent{x.x*v.x+y.x*v.y+z.x*v.z,x.y*v.x+y.y*v.y+z.y*v.z,x.z*v.x+y.z*v.y+z.z*v.z};
            face={thermalLinearInterpolation(a.x,adjacent.x,weight[f],1),thermalLinearInterpolation(a.y,adjacent.y,weight[f],1),thermalLinearInterpolation(a.z,adjacent.z,weight[f],1)};
        }else{const auto sf=area[f];const ThermalVector normal{sf.x/magnitude[f],sf.y/magnitude[f],sf.z/magnitude[f]};
            const auto x=transform[3*b],y=transform[3*b+1],z=transform[3*b+2];
            const ThermalVector boundary{x.x*a.x+y.x*a.y+z.x*a.z,x.y*a.x+y.y*a.y+z.y*a.z,x.z*a.x+y.z*a.y+z.z*a.z};
            const auto* wall=prescribed.face(b);
            const auto tail=coefficients?coefficients[b].normal:thermalCoordinate::AffineRemainder{};
            const GpuReal snGrad=wall?wall->gradient.high:(anchors||low)
                ?thermalCoordinate::Field{temperature,low,anchors,origin}.affine(c,normalInternal[b],normalBoundary[b],tail).high
                :thermalCoordinate::normalGradient(normalInternal[b],temperature[c],normalBoundary[b],origin);
            const GpuReal change=snGrad-(normal.x*boundary.x+normal.y*boundary.y+normal.z*boundary.z);
            face={boundary.x+normal.x*change,boundary.y+normal.y*change,boundary.z+normal.z*change};}}
    const auto d=direction[f];correction[f]=d.x*face.x+d.y*face.y+d.z*face.z;
}

__global__ void matrixFaceFlux(int nf,int ni,int start,const int* owner,const int* neighbour,
    const GpuReal* upper,const GpuReal* lower,const GpuReal* internal,const GpuReal* boundary,
    const GpuReal* correction,const GpuReal* temperature,const GpuReal* neighbourTemperature,
    const int* coupled,const int* adjacentCells,const GpuReal* jump,GpuReal* output,SparsePhysicalDiffusionValues physical={},GpuReal origin=0,const GpuReal* anchors=nullptr,const GpuReal* low=nullptr,FixedGradientBoundary prescribed={},
    const thermalCoordinate::BoundaryRemainder* coefficients=nullptr){
    const int i=blockIdx.x*blockDim.x+threadIdx.x,f=i+start;if(f>=nf)return;
    if(physical.active){
        if(const auto* wall=prescribed.face(f-ni)){
            const auto power=wall->conductiveFlux().times(physical.transient?-physical.area[f]:physical.area[f]);
            output[i]=power.shifted(correction[f]).high;return;
        }
    }
    if(anchors||low){
        const thermalCoordinate::Field field{temperature,low,anchors,origin};
        const int c=owner[f];
        CompensatedValue<GpuReal> power{correction[f],0};
        if(f<ni){
            const GpuReal u=physical.active?physicalDiffusionDetail::internal(physical,f):upper[f];
            if(physical.active||u==lower[f]){
                power.addProduct(u,field.difference(neighbour[f],c));
            }else{
                power.addProduct(u,field.absolute(neighbour[f]));
                power.addProduct(-lower[f],field.absolute(c));
            }
        }else{
            const int b=f-ni,other=adjacentCells[b];
            if(coupled[b]){
                const GpuReal diagonal=physical.active?physicalDiffusionDetail::boundaryDiagonal(physical,b):internal[b];
                const GpuReal source=physical.active?physicalDiffusionDetail::boundarySource(physical,b):boundary[b];
                const auto adjacent=other>=0?field.absolute(other).shifted(-jump[b])
                    :CompensatedValue<GpuReal>{neighbourTemperature[b],0};
                const auto difference=other>=0?field.difference(c,other).shifted(jump[b])
                    :field.absolute(c).minus(adjacent);
                power.addProduct(diagonal,difference);
                power.addProduct(diagonal-source,adjacent);
            }else if(physical.active){
                const GpuReal conductance=physical.gamma[f]*physical.area[f];
                const auto tail=coefficients?coefficients[b].diffusion:thermalCoordinate::AffineRemainder{};
                const auto gradient=field.affine(c,physical.gradientInternal[b],physical.gradientBoundary[b],tail);
                power.addProduct(physical.transient?-conductance:conductance,gradient);
            }else{
                power.addProduct(internal[b],field.absolute(c));
                power.add(-boundary[b]);
            }
        }
        output[i]=power.high;return;
    }
    if(f<ni){const GpuReal u=physical.active?physicalDiffusionDetail::internal(physical,f):upper[f];
        const GpuReal l=physical.active?u:lower[f];output[i]=thermalCoordinate::internalFlux(u,l,temperature[owner[f]],temperature[neighbour[f]],origin);}
    else {const int b=f-ni;const GpuReal adjacent=adjacentCells[b]>=0?temperature[adjacentCells[b]]-jump[b]:neighbourTemperature[b];
        const GpuReal bs=physical.active?physicalDiffusionDetail::boundarySource(physical,b):boundary[b];
        const GpuReal bd=physical.active?physicalDiffusionDetail::boundaryDiagonal(physical,b):internal[b];
        output[i]=thermalCoordinate::boundaryFlux(bd,bs,temperature[owner[f]],adjacent,coupled[b],adjacentCells[b]>=0,origin);}
    output[i]+=correction[f];
}

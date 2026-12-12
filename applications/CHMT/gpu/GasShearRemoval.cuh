// Included in implicitWindowGpu. One thread owns all faces of one donor.
__device__ inline void sumRemovalWarp(Real* total,Real value){
    for(int offset=16;offset;offset/=2)value+=__shfl_down_sync(0xffffffff,value,offset);
    if(threadIdx.x%32==0&&value!=0)atomicAdd(total,value);
}

// All lanes participate, including padding lanes. Empty warps skip the entire audit.
__device__ inline void auditRemoval(MechanicalRemoval& total,const MechanicalRemoval& lost,Real requested){
    if(!__any_sync(0xffffffff,requested>0))return;
    const Real share=requested>0?requested/lost.requested:0;
    for(int k=0;k<Nc;++k)sumRemovalWarp(&total.condensed[k],share*lost.condensed[k]);
    for(int k=0;k<Ns;++k)sumRemovalWarp(&total.pore[k],share*lost.pore[k]);
    sumRemovalWarp(&total.energy,share*lost.energy);
    sumRemovalWarp(&total.requested,requested);
    sumRemovalWarp(&total.limitedCells,requested>0?lost.limitedCells:0);
}

// Chemistry has already updated exchange. Shear and impact then share the same
// remaining donor fraction, irrespective of mechanism or face traversal order.
template<class Publish>
__global__ void settleMechanicalRemoval(const SolidQ* base,MaterialWindowCell* exchange,
    const int* cells,int count,const int* offsets,const int* faces,
    const Real* shearDemand,const Real* impactDemand,
    const ImplicitWindowRemovalSum* input,Publish output,PhysicalReal* fraction,
    ImplicitWindowReport* report,DeviceContext* diagnostics){
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    MechanicalRemoval lost{};
    Real shear=0,impact=0;
    if(row<count){
        const int cell=cells[row],first=offsets[row],end=offsets[row+1];
        for(int j=first;j<end;++j){
            const int f=faces[j];
            if(shearDemand)shear+=shearDemand[f];
            if(impactDemand)impact+=impactDemand[f];
        }
        const Real requested=shear+impact;
        if(!(shear>=0&&impact>=0)||!detachMechanicalMaterial(base[cell],exchange[cell],requested,fraction[cell],lost)){
            fail(diagnostics,38520,EntityKind::Cell,cell,requested);
            shear=impact=0;
        }
        const Real inverse=lost.requested>0?1/lost.requested:0;
        for(int j=first;j<end;++j){
            const int f=faces[j];
            const Real share=((shearDemand?shearDemand[f]:0)+(impactDemand?impactDemand[f]:0))*inverse;
            PhysicalReal mass[Nc];
            for(int k=0;k<Nc;++k)
                mass[k]=PhysicalReal(Real(input[f].mass[k].value())+share*lost.condensed[k]);
            output(cell,f,mass);
        }
    }
    if(shearDemand)auditRemoval(report->shear,lost,shear);
    if(impactDemand)auditRemoval(report->impact,lost,impact);
}

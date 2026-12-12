// Included in implicitWindowGpu. One thread owns all faces of one donor.
// The accepted face amounts and the solid debit are produced in a single pass.
__device__ inline void sumShearWarp(Real* total,Real value){
    for(int offset=16;offset;offset/=2)value+=__shfl_down_sync(0xffffffff,value,offset);
    if(threadIdx.x%32==0&&value!=0)atomicAdd(total,value);
}

__global__ void settleGasShear(const SolidQ* base,MaterialWindowCell* exchange,
    const int* cells,int count,const int* offsets,const int* faces,const Real* demand,
    const ImplicitWindowRemovalSum* input,ImplicitWindowRemoval* output,PhysicalReal* fraction,
    ImplicitWindowReport* report,DeviceContext* diagnostics){
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    ShearRemoval lost{};
    if(row<count){
        const int cell=cells[row],first=offsets[row],end=offsets[row+1];
        Real requested=0;
        for(int j=first;j<end;++j)requested+=demand[faces[j]];
        if(!detachShearMaterial(base[cell],exchange[cell],requested,fraction[cell],lost))
            fail(diagnostics,38520,EntityKind::Cell,cell,requested);
        const Real inverse=requested>0?1/requested:0;
        for(int j=first;j<end;++j){
            const int f=faces[j];
            const Real share=demand[f]*inverse;
            for(int k=0;k<Nc;++k)
                output[f].mass[k]=PhysicalReal(Real(input[f].mass[k].value())+share*lost.condensed[k]);
        }
    }
    // Only the small window audit uses atomics. No atomics on shared donor inventory.
    auto& total=report->shear;
    for(int k=0;k<Nc;++k)sumShearWarp(&total.condensed[k],lost.condensed[k]);
    for(int k=0;k<Ns;++k)sumShearWarp(&total.pore[k],lost.pore[k]);
    sumShearWarp(&total.energy,lost.energy);
    sumShearWarp(&total.requested,lost.requested);
    sumShearWarp(&total.limitedCells,lost.limitedCells);
}

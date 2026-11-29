__global__ void prepareLduRows(int n,const int* offsets,const int* entrySource,const int* entryKind,
    const int* boundaryOffsets,const int* boundaryIndices,const int* boundaryNeighbour,
    const GpuReal* diagonal,const GpuReal* upper,const GpuReal* lower,const GpuReal* source,
    const GpuReal* boundaryDiagonal,const GpuReal* boundarySource,GpuReal* completedDiagonal,GpuReal* rhs,GpuReal* rowSum,
    const GpuReal* boundaryJump=nullptr,GpuReal* affine=nullptr,SparsePhysicalDiffusionValues diffusion={},ResidentEquationInput input={}){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    GpuReal d=diffusion.active?physicalDiffusionDetail::diagonal(diffusion,i):diagonal[i],b=source[i],jump=0;
    for(int j=boundaryOffsets[i];j<boundaryOffsets[i+1];++j){
        const int f=boundaryIndices[j];
        const GpuReal bd=diffusion.active?physicalDiffusionDetail::boundaryDiagonal(diffusion,f):boundaryDiagonal[f];
        const GpuReal bs=diffusion.active?physicalDiffusionDetail::boundarySource(diffusion,f):boundarySource[f];
        d+=bd;
        if(boundaryNeighbour[f]==-1)b+=bs;
        if(boundaryJump)jump+=bs*boundaryJump[f];
    }
    completedDiagonal[i]=d;rhs[i]=input.completeRhs?input.completeRhs[i]:b;GpuReal sum=d;
    GpuReal magnitude=std::abs(d);
    for(int j=offsets[i]+1;j<offsets[i+1];++j){
        const int f=entrySource[j],kind=entryKind[j];
        const GpuReal value=diffusion.active?(kind==3?-physicalDiffusionDetail::boundarySource(diffusion,f):physicalDiffusionDetail::internal(diffusion,f)):(kind==1?lower[f]:kind==2?upper[f]:-boundarySource[f]);
        if(kind!=3)sum+=value;
        if(input.rowAbsoluteSum)magnitude+=std::abs(value);
    }
    for(int j=boundaryOffsets[i];j<boundaryOffsets[i+1];++j){
        const int f=boundaryIndices[j];if(boundaryNeighbour[f]!=-1)sum-=diffusion.active?physicalDiffusionDetail::boundarySource(diffusion,f):boundarySource[f];
    }
    rowSum[i]=sum;if(affine)affine[i]=input.completeRhs?GpuReal(0):jump;
    if(input.rowAbsoluteSum)input.rowAbsoluteSum[i]=magnitude;
}

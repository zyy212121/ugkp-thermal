#pragma once
__global__ void materializeCsrReductionTasksKernel
(
    DeviceState* sp,
    const int GPU_DIRECTORY_SELECTOR
)
{
    DeviceState& s=*sp;
    const int total=s.csrCellTaskOffset[s.nCells];
    const int thread=blockIdx.x*blockDim.x+threadIdx.x,stride=blockDim.x*gridDim.x;
    if(thread==0)*s.csrHeavyTaskCount=total;

    for(int c=thread;c<s.nCells;c+=stride)if(s.csrCellTaskCount[c]>1){
        const int index=atomicAdd(s.csrHeavyCellCount,1);
        if(index<0||index>=s.nCells)asm("trap;");
        s.csrMultiTaskCellList[index]=c;
    }

    for(int task=thread;task<total;task+=stride){
        int lo=0,hi=s.nCells;
        while(lo+1<hi){const int mid=lo+(hi-lo)/2;
            if(s.csrCellTaskOffset[mid]<=task)lo=mid;else hi=mid;}
        const int c=lo,local=task-s.csrCellTaskOffset[c],tile=s.csrHeavyTileParticles;
        if(local<0||local>=s.csrCellTaskCount[c]||tile<=0)asm("trap;");
        const int begin = s.cellParticleOffset[c], end = s.cellParticleOffset[c+1];
        if (GPU_DIRECTORY_SELECTOR == GPU_DIRECTORY_FULL)
        {
            writeCsrReductionTask(s, task, c, reductionTileRange(begin, end, local, tile),
                CsrReductionTaskSource::fullIndexed);
            continue;
        }
        const int base = s.preBaseCellOffset[c], baseEnd = s.preBaseCellOffset[c+1];
#if GPU_DIRECTORY_HAS_BASE_ONLY
        if (GPU_DIRECTORY_SELECTOR == static_cast<int>(HeavyDirectoryKind::baseOnly))
        {
            writeCsrReductionTask(s, task, c, reductionTileRange(base, baseEnd, local, tile),
                CsrReductionTaskSource::splitBaseDirect);
            continue;
        }
#endif
        const int count = (baseEnd - base) + (end - begin);
        writeCsrReductionTask(s, task, c, reductionTileRange(0, count, local, tile),
            CsrReductionTaskSource::splitLogical);
    }
}

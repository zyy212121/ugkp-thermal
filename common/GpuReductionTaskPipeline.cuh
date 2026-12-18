#pragma once

int submitCsrSegmentedReductionTasks(DeviceState* s,const int block,
    const HeavyDirectoryKind directoryKind,cudaStream_t stream,
    CsrReductionTaskSource source)
{
    const int countGrid=(s->nCells+1+block-1)/block;
    countCsrReductionTasksKernel<<<countGrid,block,0,stream>>>(s->deviceState,static_cast<int>(directoryKind));
    auto err=cudaGetLastError();
    if(err!=cudaSuccess){setLastError("countCsrReductionTasksKernel launch",err);return 1;}
    err=cub::DeviceScan::ExclusiveSum(s->cellScanTempStorage,s->cellScanTempBytes,
        s->csrCellTaskCount,s->csrCellTaskOffset,s->nCells+1,stream);
    if(err!=cudaSuccess){setLastError("CSR cell task count exclusive scan",err);return 1;}
    const int cellGrid=(s->nCells+block-1)/block;
    materializeCsrReductionTasksKernel<<<cellGrid,block,0,stream>>>(s->deviceState,static_cast<int>(directoryKind),source);
    err=cudaGetLastError();
    if(err!=cudaSuccess){setLastError("materializeCsrReductionTasksKernel launch",err);return 1;}
    return 0;
}
int prepareCsrSegmentedReductionTasks(DeviceState* s,const int block,
    const HeavyDirectoryKind directoryKind,
    CsrReductionTaskSource source=CsrReductionTaskSource::fullIndexed)
{
    s->csrTasksReady=0;
    if(s->csrHeavyReductionEnabled==0||s->particleCapacity<=0)return 0;
    s->csrReductionDirectoryKind=static_cast<int>(directoryKind);
    const int result=submitCsrSegmentedReductionTasks(s,block,directoryKind,
        ugkp::gpu::particleRecordingStream(s),source);
    if(result)return result;
    s->csrPreparedDirectoryKind=static_cast<int>(directoryKind);s->csrTasksReady=1;
    return 0;
}
int prepareCsrHeavyBaseReductionTasks(DeviceState* s,const int block)
{
    return prepareCsrSegmentedReductionTasks(s,block,HeavyDirectoryKind::baseOnly);
}

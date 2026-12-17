#pragma once

int submitCsrSegmentedReductionTasks(DeviceState* s,const int block,
    const GPU_DIRECTORY_PARAMETER_TYPE GPU_DIRECTORY_SELECTOR,cudaStream_t stream,
    CsrReductionTaskSource source)
{
    const int countGrid=(s->nCells+1+block-1)/block;
    countCsrReductionTasksKernel<<<countGrid,block,0,stream>>>(s->deviceState,GPU_DIRECTORY_ARGUMENT);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess){setLastError("countCsrReductionTasksKernel launch",err);return 1;}
    err=cub::DeviceScan::ExclusiveSum(s->cellScanTempStorage,s->cellScanTempBytes,
        s->csrCellTaskCount,s->csrCellTaskOffset,s->nCells+1,stream);
    if(err!=cudaSuccess){setLastError("CSR cell task count exclusive scan",err);return 1;}
    const int cellGrid=(s->nCells+block-1)/block;
    materializeCsrReductionTasksKernel<<<cellGrid,block,0,stream>>>(s->deviceState,GPU_DIRECTORY_ARGUMENT,source);
    err=cudaGetLastError();
    if(err!=cudaSuccess){setLastError("materializeCsrReductionTasksKernel launch",err);return 1;}
    return 0;
}
int prepareCsrSegmentedReductionTasks(DeviceState* s,const int block,
    const GPU_DIRECTORY_PARAMETER_TYPE GPU_DIRECTORY_SELECTOR,
    CsrReductionTaskSource source=CsrReductionTaskSource::fullIndexed)
{
    s->csrTasksReady=0;
    if(s->csrHeavyReductionEnabled==0||s->particleCapacity<=0)return 0;
#if GPU_DIRECTORY_OWNS_TILE_POLICY
    s->csrReductionDirectoryKind=static_cast<int>(GPU_DIRECTORY_SELECTOR);
#endif
    const int result=submitCsrSegmentedReductionTasks(s,block,GPU_DIRECTORY_SELECTOR,
        ugkp::gpu::particleRecordingStream(s),source);
    if(result)return result;
    s->csrPreparedDirectoryKind=GPU_DIRECTORY_ARGUMENT;s->csrTasksReady=1;
    return 0;
}

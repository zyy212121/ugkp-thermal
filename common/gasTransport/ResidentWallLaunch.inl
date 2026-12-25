namespace
{

template<bool Capture> int launchBoundaryLayer(DeviceState* s)
{
        const bool analytic=s->gasBoundaryLayerModel.config.model==ugkwp::gaswall::BoundaryLayerModel::ConstantTransport;
        const int workers=analytic?s->gasBoundaryLayer.count:s->gasBoundaryLayerModel.workspaceCount;
        if(workers<=0){setLastErrorText("boundaryLayer scratch pool is empty");return 1;}
        const auto error=launchGasBoundaryLayerPool<Capture>(s->deviceState,
            s->gasBoundaryLayerModel,s->gasBoundaryLayer.count,s->gasCaptureStream,
            nullptr,s->gasBoundaryLayer.kernelTiming!=nullptr);
        if(error!=cudaSuccess){setLastError("prepare sparse boundaryLayer profiles",error);return 1;}
        return 0;
}
}

template<class Base> struct ResidentWallGasHostPolicy:Base
{
    template<class HostState> static int prepareBoundaryLayer(HostState* s,double,double stageTime)
    {
        if(!s->gasBoundaryLayer.enabled)return 0;
        s->gasBoundaryLayerStageTime=stageTime;
        return s->gasBoundaryLayerLaunch(s);
    }
};

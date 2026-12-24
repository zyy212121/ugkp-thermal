#pragma once

template<class Cell>
inline void fitGasAdvanceBlocks(ugkp::gpu::WorkPlan& work,int turbulenceModel)
{
    using ugkp::gpu::fitWorkBlock;
    auto& cells=work.cellBlockThreads;
    auto& faces=work.faceBlockThreads;
    fitWorkBlock("gpuCellBlockThreads",cells,recoverGasPrimitivesKernel<Cell>);
    fitWorkBlock("gpuCellBlockThreads",cells,computeGasPrimitiveGradientsKernel<Cell>);
    fitWorkBlock("gpuCellBlockThreads",cells,computeGasConvectiveCourantByCellKernel<Cell,true>);
    fitWorkBlock("gpuFaceBlockThreads",faces,computeGasCourantFieldKernel<Cell,true>);
    if(turbulenceModel==0)
    {
        fitWorkBlock("gpuCellBlockThreads",cells,computeGasGradientLimiterKernel<Cell,true>);
        fitWorkBlock("gpuFaceBlockThreads",faces,computeGasInternalFaceFluxKernel<false,Cell>);
    }
    else
    {
        fitWorkBlock("gpuCellBlockThreads",cells,computeGasGradientLimiterKernel<Cell,false>);
        fitWorkBlock("gpuFaceBlockThreads",faces,computeGasInternalFaceFluxKernel<true,Cell>);
        if(turbulenceModel==3)
        {
            fitWorkBlock("gpuCellBlockThreads",cells,recoverSstPrimitivesKernel<Cell>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstWallFunctionStateKernel<Cell>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstFluxAndSourceKernel<Cell>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstFluxAndSourceKernel<Cell,SstSweep::Budget>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstFluxAndSourceKernel<Cell,SstSweep::Gather>);
            fitWorkBlock("gpuFaceBlockThreads",faces,computeSstFaceFluxKernel<Cell>);
        }
    }
}

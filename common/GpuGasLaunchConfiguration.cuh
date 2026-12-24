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
        fitWorkBlock("gpuFaceBlockThreads",faces,computeGasInternalFaceFluxKernel<false,ugkwp::FaceThermo::Single,Cell>);
        fitWorkBlock("gpuFaceBlockThreads",faces,computeGasInternalFaceFluxKernel<false,ugkwp::FaceThermo::Mixture,Cell>);
    }
    else
    {
        fitWorkBlock("gpuCellBlockThreads",cells,computeGasGradientLimiterKernel<Cell,false>);
        fitWorkBlock("gpuFaceBlockThreads",faces,computeGasInternalFaceFluxKernel<true,ugkwp::FaceThermo::Single,Cell>);
        fitWorkBlock("gpuFaceBlockThreads",faces,computeGasInternalFaceFluxKernel<true,ugkwp::FaceThermo::Mixture,Cell>);
        if(turbulenceModel==3)
        {
            fitWorkBlock("gpuFaceBlockThreads",faces,computeGasCourantFieldKernel<Cell,true,true>);
            fitWorkBlock("gpuCellBlockThreads",cells,recoverSstPrimitivesKernel<Cell>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstWallFunctionStateKernel<Cell>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstFluxAndSourceKernel<Cell>);
            fitWorkBlock("gpuCellBlockThreads",cells,applySstFluxAndSourceKernel<Cell,SstSweep::Budget>);
            fitWorkBlock("gpuCellBlockThreads",cells,applyGasFluxDivergenceByCellKernel<Cell,true>);
            fitWorkBlock("gpuFaceBlockThreads",faces,computeSstFaceFluxKernel<Cell>);
            fitWorkBlock("gpuFaceBlockThreads",faces,computeSstFaceFluxKernel<Cell,true>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::activate<Cell,true>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::activate<Cell,false>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::prepare<Cell,parabolic::R>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::prepare<Cell,parabolic::StageWeights>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::sweep<Cell,parabolic::R>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::sweep<Cell,parabolic::StageWeights>);
            fitWorkBlock("gpuCellBlockThreads",cells,parabolic::publish<Cell>);
        }
    }
}

#pragma once

struct GasCourantMaxima
{
    double convective=0, maximum=0;
};
template<class GasHostState,class Time>
int computeGasCurrentCourantField
(
    GasHostState* s, Time dt, Time scheduleTime,
    int cellBlock, int faceBlock, cudaStream_t stream,
    double localCourant=0, double localCap=0, bool reuseStencil=false, bool primitivesReady=false
)
{
    const int cellGrid = (s->nCells + cellBlock - 1)/cellBlock;
    const int faceGrid = (s->nFaces + faceBlock - 1)/faceBlock;
    const int allFaceGrid = (s->nFaces - s->nInternalFaces + faceBlock - 1)/faceBlock;

    cudaError_t err=cudaSuccess;
    if(!primitivesReady) {
        recoverGasPrimitivesKernel<<<cellGrid, cellBlock, 0, stream>>>(s->deviceState);
        err=cudaGetLastError();
        if(err!=cudaSuccess) {
            setLastError("recoverGasPrimitivesKernel launch for gas Courant",err);
            return 1;
        }
    }

    if (allFaceGrid > 0)
    {
        updateBothGasBoundaryMirrorsKernel<<<allFaceGrid, faceBlock, 0, stream>>>
            (s->deviceState,scheduleTime);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("update gas boundary mirrors for Courant",err);
            return 1;
        }
    }

    using Cell=std::remove_pointer_t<decltype(s->deviceState)>;
    // LTS uses the same conductances as a physical step. Its Courant
    // control scales the full acoustic, diffusive and source rate.
    const bool local=ugkwp::HasGasPseudoTime<Cell>::value&&localCourant>0;
    const auto weight=local?GPU_OPERATOR_R(2):GPU_OPERATOR_R(s->transportPolicy.diffusionWeight);
    const auto scratch=s->transportScratch;
    int* pureSpecies=nullptr;
    if (weight>0 && s->hostTurbulenceModel==3)
    {
        // The activation bitmap is idle until the parabolic corrector
        // clears it. Reuse it only while sampling the same Euler stage.
        if constexpr(ugkwp::GasStateTraits<Cell>::speciesCount>1)
            if(reuseStencil&&scratch.edge&&s->gasSpecies.mode==ugkwp::GasMode::MixtureFrozen)
                pureSpecies=scratch.marked;
        recoverSstPrimitivesKernel<<<cellGrid,cellBlock,0,stream>>>(s->deviceState);
        computeGasPrimitiveGradientsKernel<<<cellGrid,cellBlock,0,stream>>>(s->deviceState,false,pureSpecies);
        computeGasEddyViscosityKernel<<<cellGrid,cellBlock,0,stream>>>(s->deviceState);
        err=cudaGetLastError();
        if(err!=cudaSuccess) {setLastError("current SST transport for gas Courant",err);return 1;}
    }
    if (faceGrid > 0)
    {
        if(weight>0)
            computeGasCourantFieldKernel<Cell,true><<<faceGrid,faceBlock,0,stream>>>(
                s->deviceState,dt,false,scratch.edge,pureSpecies);
        else
            computeGasCourantFieldKernel<Cell><<<faceGrid,faceBlock,0,stream>>>(s->deviceState,dt);
        err=cudaGetLastError();
        if(err!=cudaSuccess) {setLastError("computeGasCourantFieldKernel launch",err);return 1;}
    }
    if(weight>0)
        computeGasConvectiveCourantByCellKernel<Cell,true><<<cellGrid,cellBlock,0,stream>>>(
            s->deviceState,dt,false,weight,scratch.edge,scratch.rate,GPU_OPERATOR_R(localCourant),localCap);
    else
        computeGasConvectiveCourantByCellKernel<Cell><<<cellGrid,cellBlock,0,stream>>>(s->deviceState,dt);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError
        (
            "computeGasConvectiveCourantByCellKernel launch",
            err
        );
        return 1;
    }

    return 0;
}


template<class GasHostState,class Time,class MaximumReduction>
int computeGasCurrentCourant
(
    GasHostState* s, Time dt, Time scheduleTime,
    int cellBlock, int faceBlock, cudaStream_t stream,
    GasCourantMaxima& result, MaximumReduction maximumReduction
)
{
    if(computeGasCurrentCourantField(s,dt,scheduleTime,cellBlock,faceBlock,stream))return 1;
    GasCourantMaxima computed;
    if(maximumReduction(s->gasFluxPositivityScale,s->nCells,stream,computed.convective))return 1;
    computed.maximum=computed.convective;
    result=computed;
    return 0;
}

#pragma once
#include <type_traits>
#include "gasTransport/GasPseudoTime.H"
#include "gasTransport/GasStateView.H"
#include "gasTransport/GasBoundaryLayerHost.H"
#include "operators/advanceGasChemistryKernel.cuh"

enum class GasStageInputs { Conservative, Primitive, Courant, CourantSst, WallCourant, WallPreflight };

template<class Host>
GasStageInputs gasCourantInputs(const Host& state)
{
    bool sampled=state.transportPolicy.diffusionWeight>0;
    if constexpr(ugkwp::HasGasPseudoTime<Host>::value)sampled=sampled||state.gasSteadyMode;
    return state.hostTurbulenceModel==3 && sampled
        ? GasStageInputs::CourantSst : GasStageInputs::Courant;
}

template<class Host>
bool carryGasPrimitives(const Host& state)
{
    return state.advanceRecording && state.advanceGraph && state.advanceGraph->pureGas
        && !state.advanceGraph->extension && !ugkwp::gasBoundaryLayerEnabled(state)
        && state.gasSpecies.mode==ugkwp::GasMode::MixtureFrozen;
}

template<class Host>
GasStageInputs pureGasStageInputs(const Host& state)
{
    bool fresh=state.transportPolicy.diffusionWeight>0;
    if constexpr(ugkwp::HasGasPseudoTime<Host>::value)fresh=fresh||state.gasSteadyMode;
    if(state.advanceRecording && state.advanceGraph && state.advanceGraph->pureGas
        && fresh && !ugkwp::gasBoundaryLayerEnabled(state))
        return gasCourantInputs(state);
    return carryGasPrimitives(state) ? GasStageInputs::Primitive : GasStageInputs::Conservative;
}

template<class GasHostState>
int advanceGasEulerSubstage(GasHostState* s, const GasHostPolicy::Time dt,
    const GasHostPolicy::Time ledgerDt, const GasHostPolicy::Time requestedTime,
    const bool nativeRefinement=false, const GasStageInputs inputs=GasStageInputs::Conservative,
    const bool firstStage=true)
{
    const bool gradientsReady=inputs==GasStageInputs::CourantSst;
    const bool mirrorsReady=gradientsReady || inputs==GasStageInputs::Courant;
    const GasHostPolicy::Time stageTime = ugkwp::gasStageTime(*s, requestedTime);
    const int cellBlock = s->fixedCellBlockThreads;
    const int faceBlock = s->fixedFaceBlockThreads;
    const int cellGrid = (s->nCells + cellBlock - 1)/cellBlock;
    const int faceGrid = (s->nFaces + faceBlock - 1)/faceBlock;
    const int boundaryGrid = (s->nFaces - s->nInternalFaces + faceBlock - 1)/faceBlock;
    cudaError_t err = cudaSuccess;
    const bool preparedBoundaryLayer=ugkwp::gasBoundaryLayerPreparationReusable(*s,dt,stageTime);

    if (inputs==GasStageInputs::Conservative)
    {
        recoverGasPrimitivesKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("recoverGasPrimitivesKernel gas stage", err);
            return 1;
        }
    }
    const bool layer=ugkwp::gasBoundaryLayerEnabled(*s);
    const auto updateMirrors=[&]() -> int
    {
        if (boundaryGrid > 0 && !preparedBoundaryLayer)
        {
            updateRiemannBoundaryMirrorKernel<<<boundaryGrid, faceBlock, 0, s->gasCaptureStream>>>(s->deviceState,stageTime);
            err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                setLastError("updateRiemannBoundaryMirrorKernel gas stage", err);
                return 1;
            }
        }
        return 0;
    };
    if(!layer && !mirrorsReady && updateMirrors())return 1;
    // Preflight has recovered rhoK/rhoOmega and imposed this stage's owner omega.
    // Eddy viscosity and SST face quantities still require the current wall.
    const bool currentSst=firstStage && preparedBoundaryLayer && inputs==GasStageInputs::WallPreflight;
    if (s->hostTurbulenceModel == 3 && !gradientsReady && !currentSst)
    {
        recoverSstPrimitivesKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("recoverSstPrimitivesKernel gas stage", err);
            return 1;
        }
    }
    if(layer && updateMirrors())return 1;
    if(layer && !preparedBoundaryLayer)
    {
        computeGasPrimitiveGradientsKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err=cudaGetLastError();
        if(err!=cudaSuccess){setLastError("wall stage primitive gradients",err);return 1;}
    }
    if(ugkwp::prepareGasBoundaryLayerStage<GasHostPolicy>(s,dt,stageTime,false)!=0)
    {setLastErrorText("boundaryLayer stage preparation failed");return 1;}
    if (s->hostTurbulenceModel == 3 && layer && !preparedBoundaryLayer)
    {
        applySstWallFunctionStateKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("applySstWallFunctionStateKernel gas stage", err);
            return 1;
        }
    }
    if (s->hostGasFluxScheme == 7 && !ugkwp::mixtureGasActive(*s))
    {
        computeGasHllcAdcSensorKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("computeGasHllcAdcSensorKernel launch", err);
            return 1;
        }
    }
    if(!layer && !gradientsReady)
    {
        computeGasPrimitiveGradientsKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("computeGasPrimitiveGradientsKernel launch", err);
            return 1;
        }
    }
    using CellState=std::remove_pointer_t<decltype(s->deviceState)>;
    const bool laminar=s->hostTurbulenceModel==0;
    const bool mixture=ugkwp::mixtureGasActive(*s);
    const bool independentSpecies=ugkwp::GasStateTraits<CellState>::speciesCount>1 && mixture;
    if(laminar || independentSpecies || s->hostGasReconstruction==1) {
        if(laminar)
            computeGasGradientLimiterKernel<CellState,true><<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        else
            computeGasGradientLimiterKernel<<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err=cudaGetLastError();
        if(err!=cudaSuccess) {
            setLastError("computeGasGradientLimiterKernel launch",err);
            return 1;
        }
    }
    if (!laminar && !gradientsReady) {
        computeGasEddyViscosityKernel<<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(s->deviceState);
        err=cudaGetLastError();
        if (err!=cudaSuccess) {
            setLastError("computeGasEddyViscosityKernel launch",err);
            return 1;
        }
    }
    if (faceGrid <= 0)
    {
        return 0;
    }
    const auto launchFaces=[&](auto interior,auto general){
        int firstFace=0,interiorGrid=0;
        if(s->hostGasReconstruction==0 && s->nInternalFaces>0){
            ugkp::gpu::KernelResources resources;
            err=ugkp::gpu::kernelResources(interior,faceBlock,0,resources);
            if(err!=cudaSuccess)return;
            const int wave=resources.multiprocessors*resources.blocksPerMultiprocessor;
            const int blocks=1+(s->nInternalFaces-1)/faceBlock;
            if(wave>0 && (blocks>wave || boundaryGrid==0)){
                firstFace=s->nInternalFaces;
                interiorGrid=blocks;
            }
        }
        const int generalGrid=firstFace?boundaryGrid:faceGrid;
        if(interiorGrid>0){
            interior<<<interiorGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState,dt,nativeRefinement,0);
            err=cudaGetLastError();
            if(err!=cudaSuccess)return;
        }
        if(generalGrid>0){
            general<<<generalGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState,dt,nativeRefinement,firstFace);
            err=cudaGetLastError();
        }
    };
    withGasFaceKernels<CellState>(s->hostTurbulenceModel,mixture,launchFaces);
    if (err != cudaSuccess)
    {
        setLastError("computeGasInternalFaceFluxKernel launch", err);
        return 1;
    }
    if (s->hasPeriodicFaces && boundaryGrid>0)
    {
        enforcePeriodicGasFluxAntisymmetryKernel<<<boundaryGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("enforcePeriodicGasFluxAntisymmetryKernel launch", err);
            return 1;
        }
    }


    if (GasHostPolicy::applyFaceSources(s, dt, stageTime) != 0) return 1;
    computeGasFluxPositivityScaleKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState, dt);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("computeGasFluxPositivityScaleKernel launch", err);
        return 1;
    }
    const auto limitFlux=[&] {
        applyGasFluxPositivityScaleKernel<<<faceGrid,faceBlock,0,s->gasCaptureStream>>>
            (s->deviceState,nativeRefinement);
    };
    if constexpr (HasBoundaryHeatPower<GasHostState>::value)
    {
        if (s->shearLaw.timeScale>0)
            applyGasFluxPositivityScaleKernel<true><<<faceGrid,faceBlock,0,s->gasCaptureStream>>>
                (s->deviceState,nativeRefinement,ledgerDt,firstStage);
        else limitFlux();
    }
    else limitFlux();
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("applyGasFluxPositivityScaleKernel launch", err);
        return 1;
    }
    if (GasHostPolicy::accumulateWallEnergy(s, ledgerDt) != 0) return 1;
    if (s->hasPeriodicFaces && boundaryGrid>0)
    {
        enforcePeriodicGasFluxAntisymmetryKernel<<<boundaryGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError
            (
                "enforcePeriodicGasFluxAntisymmetryKernel post-scale launch",
                err
            );
            return 1;
        }
    }
    if (s->hostTurbulenceModel == 3)
    {
        computeSstGradientsKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("computeSstGradientsKernel launch", err);
            return 1;
        }
        using Cell=std::remove_pointer_t<decltype(s->deviceState)>;
        if(s->transportPolicy.parabolicCorrection && !gradientsReady)
            computeSstFaceFluxKernel<Cell,true><<<faceGrid,faceBlock,0,s->gasCaptureStream>>>(
                s->deviceState,s->transportScratch.edge);
        else
            computeSstFaceFluxKernel<Cell><<<faceGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("computeSstFaceFluxKernel launch", err);
            return 1;
        }
        if (s->hasPeriodicFaces && boundaryGrid>0)
        {
            enforcePeriodicSstFluxAntisymmetryKernel<<<boundaryGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState);
            err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                setLastError("enforcePeriodicSstFluxAntisymmetryKernel launch", err);
                return 1;
            }
        }
        if(s->transportPolicy.parabolicCorrection) {
            if(!ugkwp::gasVolumeSstTransport(*s)) {setLastErrorText("parabolic correction does not support boundary layer flux ledgers");return 1;}
            err=parabolic::correct(s,dt,gradientsReady);
            if(err!=cudaSuccess){setLastError("parabolic transport correction",err);return 1;}
        }
        if (s->transportPolicy.limitSstOutflow)
        {
            applySstFluxAndSourceKernel<Cell,SstSweep::Budget><<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(
                s->deviceState,dt,nativeRefinement,s->hostGasTimeIntegrator==1,s->transportCounts);
            err=cudaGetLastError();
            if(err!=cudaSuccess){setLastError("SST donor budget launch",err);return 1;}
        }
        else
            applySstFluxAndSourceKernel<Cell><<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(
                s->deviceState,dt,nativeRefinement,s->hostGasTimeIntegrator==1);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("applySstFluxAndSourceKernel launch", err);
            return 1;
        }
    }
    if(s->hostTurbulenceModel==3&&s->transportPolicy.limitSstOutflow)
        applyGasFluxDivergenceByCellKernel<std::remove_pointer_t<decltype(s->deviceState)>,true>
            <<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(s->deviceState,dt,nativeRefinement);
    else
        applyGasFluxDivergenceByCellKernel<<<cellGrid,cellBlock,0,s->gasCaptureStream>>>(
            s->deviceState,dt,nativeRefinement);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("applyGasFluxDivergenceByCellKernel launch", err);
        return 1;
    }
    recoverGasPrimitivesKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("recoverGasPrimitivesKernel post-gas launch", err);
        return 1;
    }
    if (s->hostTurbulenceModel == 3)
    {
        recoverSstPrimitivesKernel<<<cellGrid, cellBlock, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("recoverSstPrimitivesKernel post-gas launch", err);
            return 1;
        }
    }
    return 0;
}

template<class GasHostState>
int blendGasRungeKuttaStage
(
    GasHostState* s,
    const double stageWeight,
    const bool nativeRefinement=false
)
{
    const int block = s->fixedCellBlockThreads;
    const int cellGrid = (s->nCells + block - 1)/block;
    blendGasConservativeStateKernel<<<cellGrid, block, 0, s->gasCaptureStream>>>
    (
        s->deviceState,
        stageWeight, nativeRefinement
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("blendGasConservativeStateKernel launch", err);
        return 1;
    }
    recoverGasPrimitivesKernel<<<cellGrid, block, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("recoverGasPrimitivesKernel after RK blend", err);
        return 1;
    }
    if (s->hostTurbulenceModel == 3)
    {
        recoverSstPrimitivesKernel<<<cellGrid, block, 0, s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
        err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            setLastError("recoverSstPrimitivesKernel after RK blend", err);
            return 1;
        }
    }
    return 0;
}

template<class GasHostState>
int advanceGasFluxStage(GasHostState* s, const GasHostPolicy::Time dt,
    const GasHostPolicy::Time requestedTime, const bool nativeRefinement=false,
    const GasStageInputs inputs=GasStageInputs::Conservative)
{
    const GasHostPolicy::Time simulationTime = ugkwp::gasStageTime(*s, requestedTime);

    const int preparationCellBlock = s->fixedCellBlockThreads;
    const int preparationFaceBlock = s->fixedFaceBlockThreads;
    const int preparationCellGrid =
        (s->nCells + preparationCellBlock - 1)/preparationCellBlock;
    const int preparationFaceGrid =
        (s->nFaces - s->nInternalFaces + preparationFaceBlock - 1)/preparationFaceBlock;
    cudaError_t preparationError=cudaSuccess;
    if(inputs==GasStageInputs::Conservative){
        recoverGasPrimitivesKernel<<<preparationCellGrid, preparationCellBlock, 0, s->gasCaptureStream>>>
        (
            s->deviceState,nativeRefinement);
        preparationError = cudaGetLastError();
        if (preparationError != cudaSuccess)
        {
            setLastError
            (
                "recoverGasPrimitivesKernel before gas advance",
                preparationError
            );
            return 1;
        }
    }
    const bool mirrored=inputs==GasStageInputs::Courant || inputs==GasStageInputs::CourantSst;
    const auto firstInputs=(mirrored || inputs==GasStageInputs::WallPreflight) ? inputs : GasStageInputs::Primitive;
    if (preparationFaceGrid > 0 && !mirrored
        && !ugkwp::gasBoundaryLayerPreparationReusable(*s,dt,simulationTime))
    {
        updateLegacyGasBoundaryMirrorKernel
            <<<preparationFaceGrid, preparationFaceBlock, 0, s->gasCaptureStream>>>(s->deviceState, simulationTime);
        preparationError = cudaGetLastError();
        if (preparationError != cudaSuccess)
        {
            setLastError
            (
                "updateLegacyGasBoundaryMirrorKernel before gas advance",
                preparationError
            );
            return 1;
        }
    }

    if (s->hostGasTimeIntegrator == 1)
    {
        return advanceGasEulerSubstage(s, dt, dt, simulationTime, nativeRefinement, firstInputs);
    }

    const int block = s->fixedCellBlockThreads;
    const int cellGrid = (s->nCells + block - 1)/block;
    saveGasConservativeStateKernel<<<cellGrid, block, 0, s->gasCaptureStream>>>(s->deviceState);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("saveGasConservativeStateKernel launch", err);
        return 1;
    }

    const GasHostPolicy::Time firstLedgerDt = GasHostPolicy::firstLedgerDt(s, dt);
    if (advanceGasEulerSubstage(s, dt, firstLedgerDt, simulationTime, nativeRefinement, firstInputs) != 0)
    {
        return 1;
    }
    if (advanceGasEulerSubstage(s, dt, firstLedgerDt, simulationTime+dt, nativeRefinement, GasStageInputs::Primitive, false) != 0)
    {
        return 1;
    }

    if (s->hostGasTimeIntegrator == 2)
    {

        return blendGasRungeKuttaStage(s,0.5,nativeRefinement);
    }
    if (s->hostGasTimeIntegrator != 3)
    {
        setLastErrorText("invalid resident gas time-integrator selector");
        return 1;
    }

    if (blendGasRungeKuttaStage(s,0.25,nativeRefinement) != 0)
    {
        return 1;
    }
    if (advanceGasEulerSubstage(s, dt, GasHostPolicy::finalLedgerDt(dt), simulationTime+dt*GasHostPolicy::Time(0.5), nativeRefinement, GasStageInputs::Primitive, false) != 0)
    {
        return 1;
    }
    return blendGasRungeKuttaStage(s,2./3.,nativeRefinement);
}

template<class GasHostState>
int finaliseGasBoundaryStage(GasHostState* s, const GasHostPolicy::Time dt, const GasHostPolicy::Time requestedTime, bool wave=true)
{
    const GasHostPolicy::Time simulationTime = ugkwp::gasStageTime(*s, requestedTime);
    const int block = s->fixedFaceBlockThreads;
    const int allFaceGrid = (s->nFaces - s->nInternalFaces + block - 1)/block;
    if (allFaceGrid <= 0)
    {
        return 0;
    }

    updateBothGasBoundaryMirrorsKernel<<<allFaceGrid, block, 0, s->gasCaptureStream>>>
        (s->deviceState,simulationTime);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError("update gas boundary mirrors at end of stage", err);
        return 1;
    }

    if(!wave)return 0;
    updateWaveTransmissivePressureBoundaryKernel<<<allFaceGrid, block, 0, s->gasCaptureStream>>>
    (
        s->deviceState,
        dt
    );
    err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        setLastError
        (
            "updateWaveTransmissivePressureBoundaryKernel final gas boundary",
            err
        );
        return 1;
    }
    return 0;
}

template<class State>
__global__ void finishResidentGasIntervalKernel(State* state)
{
    if(!blockIdx.x&&!threadIdx.x)state->gasResidentInterval.active=false;
}

template<class Policy,class State,class Time>
auto prepareResidentGasGraphCapture(State* state,Time dt,Time time,bool prepared,int)
    -> decltype(Policy::prepareGraphCapture(state,dt,time,prepared),void())
{Policy::prepareGraphCapture(state,dt,time,prepared);}
template<class Policy,class State,class Time>
void prepareResidentGasGraphCapture(State*,Time,Time,bool,long){}
template<class Policy,class State,class Time>
auto publishResidentGasGraphReplay(State* state,Time dt,Time time,int)
    -> decltype(Policy::publishGraphReplay(state,dt,time),void())
{Policy::publishGraphReplay(state,dt,time);}
template<class Policy,class State,class Time>
void publishResidentGasGraphReplay(State*,Time,Time,long){}

template<class GasHostState>
int advanceResidentGasGraph(GasHostState* s,const GasHostPolicy::Time dt,
    const GasHostPolicy::Time requestedTime,const bool finalBoundary)
{
    const auto simulationTime=ugkwp::gasStageTime(*s,requestedTime);
    const bool prepared=ugkwp::gasBoundaryLayerPreparationReusable(*s,dt,simulationTime);
    ugkwp::GasResidentInterval interval;
    interval.dt=dt;interval.begin=simulationTime;
    interval.end=simulationTime+dt;interval.middle=simulationTime+dt*GasHostPolicy::Time(0.5);
    interval.active=true;
    if constexpr(ugkwp::HasGasFrozenBoundaryTime<GasHostState>::value)
        interval.frozen=s->gasSteadyBoundaryFrozen;
    else if constexpr(ugkwp::HasGasSteadyTime<GasHostState>::value)
        interval.frozen=s->gasSteadyMode;
    const auto executionStream=s->gasCaptureStream;
    if(!s->gasGraphExec || s->gasGraphDt!=s->gasGraphDt
        ||s->gasGraphIncludesBoundary!=finalBoundary||s->gasGraphPreparedBoundary!=prepared
        ||s->gasGraphFrozenBoundary!=interval.frozen)
    {
        auto error=cudaSuccess;
        if(s->gasGraphExec){error=cudaGraphExecDestroy(s->gasGraphExec);s->gasGraphExec=nullptr;}
        if(error==cudaSuccess&&s->gasGraph){error=cudaGraphDestroy(s->gasGraph);s->gasGraph=nullptr;}
        if(error!=cudaSuccess){setLastError("release resident gas graph",error);return 1;}
        s->gasGraphIntervalNode=nullptr;s->gasGraphIntervalSubmitted=false;


        if(!s->gasGraphClock){
            error=cudaMalloc(reinterpret_cast<void**>(&s->gasGraphClock),sizeof(ugkwp::GasResidentInterval));
            if(error!=cudaSuccess){setLastError("allocate resident gas clock",error);return 1;}
        }
        cudaStream_t capture=nullptr;
        error=cudaStreamCreateWithFlags(&capture,cudaStreamNonBlocking);
        if(error!=cudaSuccess){setLastError("create resident gas capture stream",error);return 1;}
        error=cudaStreamBeginCapture(capture,cudaStreamCaptureModeThreadLocal);
        if(error!=cudaSuccess){cudaStreamDestroy(capture);setLastError("capture resident gas step",error);return 1;}
        s->gasCaptureStream=capture;


        if constexpr(ugkwp::GasBoundaryLayerCapability<GasHostState>::value)
            if(prepared){s->gasBoundaryLayer.preparedInterval=1;
                s->gasBoundaryLayer.preparedTime=ugkwp::gasStageTime(*s,0.0);}
        prepareResidentGasGraphCapture<GasHostPolicy>(s,dt,simulationTime,prepared,0);
        ugkwp::setResidentGasIntervalKernel<<<1,1,0,capture>>>(s->deviceState,s->gasGraphClock,interval,false);
        int status=advanceGasFluxStage(s,GasHostPolicy::Time(1),GasHostPolicy::Time(0));
        if(!status&&finalBoundary)status=finaliseGasBoundaryStage(s,GasHostPolicy::Time(1),GasHostPolicy::Time(1));
        finishResidentGasIntervalKernel<<<1,1,0,capture>>>(s->deviceState);
        error=cudaStreamEndCapture(capture,&s->gasGraph);
        const auto destroyError=cudaStreamDestroy(capture);
        s->gasCaptureStream=executionStream;
        if(status)return status;
        if(error!=cudaSuccess){setLastError("finish resident gas capture",error);return 1;}
        if(destroyError!=cudaSuccess){setLastError("release resident gas capture stream",destroyError);return 1;}
        size_t count=0;
        error=cudaGraphGetNodes(s->gasGraph,nullptr,&count);
        if(error!=cudaSuccess){setLastError("resident gas node count",error);return 1;}
        std::vector<cudaGraphNode_t> nodes(count);
        error=cudaGraphGetNodes(s->gasGraph,nodes.data(),&count);
        if(error!=cudaSuccess){setLastError("resident gas nodes",error);return 1;}
        using Device=typename std::remove_pointer<decltype(s->deviceState)>::type;
        for(auto node:nodes){
            cudaGraphNodeType type;error=cudaGraphNodeGetType(node,&type);
            if(error!=cudaSuccess){setLastError("resident gas node type",error);return 1;}
            if(type!=cudaGraphNodeTypeKernel)continue;
            cudaKernelNodeParams params{};error=cudaGraphKernelNodeGetParams(node,&params);
            if(error!=cudaSuccess){setLastError("resident gas node parameters",error);return 1;}
            if(params.func==reinterpret_cast<void*>(ugkwp::setResidentGasIntervalKernel<Device>)){
                s->gasGraphIntervalNode=node;params.kernelParams=nullptr;params.extra=nullptr;
                s->gasGraphIntervalParams=params;
            }
        }
        if(!s->gasGraphIntervalNode){setLastErrorText("resident gas interval node unavailable");return 1;}
        error=cudaGraphInstantiate(&s->gasGraphExec,s->gasGraph,nullptr,nullptr,0);
        if(error!=cudaSuccess){setLastError("instantiate resident gas graph",error);return 1;}
        s->gasGraphIncludesBoundary=finalBoundary;s->gasGraphPreparedBoundary=prepared;
        s->gasGraphFrozenBoundary=interval.frozen;s->gasGraphDt=dt;


        s->gasGraphLastInterval=interval;s->gasGraphIntervalSubmitted=true;
        s->gasGraphAdvancesInterval=false;
    }
    auto error=cudaSuccess;
    bool advance=s->gasGraphIntervalSubmitted
        &&ugkwp::canAdvanceGasResidentInterval(s->gasGraphLastInterval,interval);
    if(!s->gasGraphIntervalSubmitted||advance!=s->gasGraphAdvancesInterval
        ||(!advance&&!ugkwp::sameGasResidentInterval(interval,s->gasGraphLastInterval))){
        auto* device=s->deviceState;auto* clock=s->gasGraphClock;
        void* args[]={&device,&clock,&interval,&advance};
        auto params=s->gasGraphIntervalParams;params.kernelParams=args;
        error=cudaGraphExecKernelNodeSetParams(s->gasGraphExec,s->gasGraphIntervalNode,&params);
        if(error==cudaSuccess)s->gasGraphAdvancesInterval=advance;
    }
    if(error==cudaSuccess)error=cudaGraphLaunch(s->gasGraphExec,executionStream);
    if(error==cudaSuccess){s->gasGraphLastInterval=interval;s->gasGraphIntervalSubmitted=true;}
    if(error!=cudaSuccess){setLastError("replay resident gas step",error);return 1;}
    if constexpr(ugkwp::GasBoundaryLayerCapability<GasHostState>::value){
        s->gasBoundaryLayer.preparedFirstStage=false;
        s->gasBoundaryLayerStageTime=ugkwp::gasStageTime(*s,
            simulationTime+(s->hostGasTimeIntegrator==1?0:s->hostGasTimeIntegrator==2?dt:dt*GasHostPolicy::Time(0.5)));
    }
    publishResidentGasGraphReplay<GasHostPolicy>(s,dt,simulationTime,0);
    return 0;
}
template<class GasHostState>
int advancePureGasGraph(GasHostState* s,const GasHostPolicy::Time dt,const GasHostPolicy::Time time)
{return advanceResidentGasGraph(s,dt,time,true);}

template<class State,class=void>struct HasResidentGasGraph:std::false_type{};
template<class State>struct HasResidentGasGraph<State,std::void_t<decltype(std::declval<State>().gasGraphExec),
    decltype(std::declval<State>().deviceState->gasResidentInterval),
    decltype(std::declval<State>().gasGraphIntervalNode),
    decltype(std::declval<State>().gasGraphLastInterval),
    decltype(std::declval<State>().gasGraphIntervalSubmitted),
    decltype(std::declval<State>().gasGraphAdvancesInterval),
    decltype(std::declval<State>().gasGraphClock)>>:std::true_type{};
template<class GasHostState>
int advanceGasFluxScheduled(GasHostState* s,const GasHostPolicy::Time dt,
    const GasHostPolicy::Time time,const bool nativeRefinement=false,GasStageInputs inputs=GasStageInputs::Conservative)
{
#ifndef UGKP_DEVELOPMENT_PROBES
    if constexpr(HasResidentGasGraph<GasHostState>::value){
        if(s->gasGraphMode<0){const char* value=std::getenv("UGKP_GAS_GRAPH");
            s->gasGraphMode=!value||std::strcmp(value,"1")==0;}
        if(s->gasGraphMode&&!nativeRefinement)return advanceResidentGasGraph(s,dt,time,false);
    }
#endif
    return advanceGasFluxStage(s,dt,time,nativeRefinement,inputs);
}

template<class Policy,class State>
auto validateGasTrialState(State* s,bool nativeRefinement,int)
    -> decltype(Policy::validate(s,nativeRefinement))
{return Policy::validate(s,nativeRefinement);}
template<class Policy,class State>
int validateGasTrialState(State* s,bool,long)
{return Policy::validate(s);}

template<class Policy,class State,class Time>
auto applyGasTrialSources(State* s,Time dt,bool nativeRefinement,int)
    -> decltype(Policy::applySources(s,dt,nativeRefinement))
{return Policy::applySources(s,dt,nativeRefinement);}
template<class Policy,class State,class Time>
int applyGasTrialSources(State* s,Time dt,bool,long)
{return Policy::applySources(s,dt);}

template<class TrialPolicy,class GasHostState>
int prepareGasTrialTransport(GasHostState* s,const GasHostPolicy::Time dt,
    const GasHostPolicy::Time requestedTime=GasHostPolicy::Time(0),
    const bool nativeRefinement=false,bool primitivesReady=false)
{
    const GasHostPolicy::Time simulationTime = ugkwp::gasStageTime(*s, requestedTime);
    if constexpr (ugkwp::GasStateTraits<GasHostState>::speciesCount > 0)
    {
        {
            const int block=s->fixedCellBlockThreads,grid=(s->nCells+block-1)/block;
            const bool chemistry=s->gasSpecies.mode==ugkwp::GasMode::MixtureChemistry;
            if(chemistry)
            {
                advanceGasChemistryKernel<<<grid,block,0,s->gasCaptureStream>>>
                    (s->deviceState,dt*GasHostPolicy::Time(0.5),TrialPolicy::stageVolumes(s,false),nativeRefinement);
                const auto error=cudaGetLastError();
                if(error!=cudaSuccess){setLastError("pre-transport gas chemistry",error);return 1;}
            }
            if(!primitivesReady||chemistry){
                recoverGasPrimitivesKernel<<<grid,block,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
                const auto recoveryError=cudaGetLastError();
                if(recoveryError!=cudaSuccess){setLastError("pre-transport mixture recovery",recoveryError);return 1;}
            }
            if(ugkwp::gasBoundaryLayerEnabled(*s))
            {

                if(s->hostTurbulenceModel==3)
                {
                    recoverSstPrimitivesKernel<<<grid,block,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
                    const auto error=cudaGetLastError();
                    if(error!=cudaSuccess){setLastError("wall preflight SST recovery",error);return 1;}
                }
                const int faceBlock=s->fixedFaceBlockThreads,faceGrid=(s->nFaces-s->nInternalFaces+faceBlock-1)/faceBlock;
                if(faceGrid>0)
                {
                    updateBothGasBoundaryMirrorsKernel<<<faceGrid,faceBlock,0,s->gasCaptureStream>>>(s->deviceState,simulationTime);
                    const auto error=cudaGetLastError();
                    if(error!=cudaSuccess){setLastError("wall preflight boundary mirrors",error);return 1;}
                }
                computeGasPrimitiveGradientsKernel<<<grid,block,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
                const auto gradientError=cudaGetLastError();
                if(gradientError!=cudaSuccess){setLastError("wall preflight primitive gradients",gradientError);return 1;}
                if(ugkwp::prepareGasBoundaryLayerStage<GasHostPolicy>(s,dt,simulationTime,true)!=0)
                {setLastErrorText("boundaryLayer preflight preparation failed");return 1;}
                if(s->hostTurbulenceModel==3)
                {
                    applySstWallFunctionStateKernel<<<grid,block,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
                    const auto error=cudaGetLastError();
                    if(error!=cudaSuccess){setLastError("wall preflight owner omega",error);return 1;}
                }
            }
            if(validateGasTrialState<TrialPolicy>(s,nativeRefinement,0)!=0)return 1;


        }
    }
    return 0;
}

template<class TrialPolicy,class State>
int advancePreparedGasTransport(State* state,GasHostPolicy::Time dt,GasHostPolicy::Time time,
    bool nativeRefinement=false,GasStageInputs available=GasStageInputs::Conservative){
    if(prepareGasTrialTransport<TrialPolicy>(state,dt,time,nativeRefinement,
        available!=GasStageInputs::Conservative))return 1;
    const bool retained=ugkwp::GasStateTraits<State>::speciesCount>0&&!ugkwp::gasBoundaryLayerEnabled(*state);
    const bool wallReady=available==GasStageInputs::WallCourant && !nativeRefinement
        && ugkwp::GasStateTraits<State>::speciesCount>0
        && ugkwp::gasBoundaryLayerPreparationReusable(*state,dt,ugkwp::gasStageTime(*state,time));
    const auto inputs=wallReady ? GasStageInputs::WallPreflight
        : retained && available==GasStageInputs::Conservative
        ? GasStageInputs::Primitive : available;
    return advanceGasFluxScheduled(state,dt,time,nativeRefinement,inputs);
}

template<class TrialPolicy,class GasHostState>
int finaliseGasTrialSources(GasHostState* s,const GasHostPolicy::Time dt,
    const bool nativeRefinement=false)
{
    if constexpr (ugkwp::GasStateTraits<GasHostState>::speciesCount > 0)
    {
        if(ugkwp::mixtureGasActive(*s))
        {
            const int block=s->fixedCellBlockThreads,grid=(s->nCells+block-1)/block;
            const bool chemistry=s->gasSpecies.mode==ugkwp::GasMode::MixtureChemistry;
            if(chemistry)
            {
                advanceGasChemistryKernel<<<grid,block,0,s->gasCaptureStream>>>
                    (s->deviceState,dt*GasHostPolicy::Time(0.5),TrialPolicy::stageVolumes(s,true),nativeRefinement);
                const auto error=cudaGetLastError();
                if(error!=cudaSuccess){setLastError("post-transport gas chemistry",error);return 1;}
            }
            if(chemistry || TrialPolicy::sourceRecoveryRequired(s)) {
                recoverGasPrimitivesKernel<<<grid,block,0,s->gasCaptureStream>>>(s->deviceState,nativeRefinement);
                const auto error=cudaGetLastError();
                if(error!=cudaSuccess){setLastError("post-source mixture recovery",error);return 1;}
            }
            if(validateGasTrialState<TrialPolicy>(s,nativeRefinement,0)!=0)return 1;
        }
    }
    return 0;
}

template<class TrialPolicy, class GasHostState>
int advanceGasTrial
(
    GasHostState* s,
    const GasHostPolicy::Time dt,
    const GasHostPolicy::Time simulationTime,
    const bool nativeRefinement=false, GasStageInputs available=GasStageInputs::Conservative
)
{
    ugkwp::invalidateGasBoundaryLayerPreparation(*s);
    if (TrialPolicy::begin(s) != 0)
    { ugkwp::invalidateGasBoundaryLayerPreparation(*s); return 1; }
    if (advancePreparedGasTransport<TrialPolicy>(s,dt,simulationTime,nativeRefinement,available) != 0
        || (!nativeRefinement && validateGasTrialState<TrialPolicy>(s,nativeRefinement,0) != 0)
        || applyGasTrialSources<TrialPolicy>(s,dt,nativeRefinement,0) != 0
        || finaliseGasTrialSources<TrialPolicy>(s,dt,nativeRefinement) != 0
        || finaliseGasBoundaryStage(s, dt, simulationTime+dt) != 0
        || validateGasTrialState<TrialPolicy>(s,nativeRefinement,0) != 0
        || TrialPolicy::commit(s) != 0)
    { ugkwp::invalidateGasBoundaryLayerPreparation(*s); return 1; }
    return 0;
}

template<class TrialPolicy,class Host>
int advanceGasRequestedInterval(Host* state,GasHostPolicy::Time dt,GasHostPolicy::Time end)
{
    if (TrialPolicy::beginInterval(state)) return 1;
    const auto available=state->gasSpecies.mode==ugkwp::GasMode::MixtureFrozen
        ? pureGasStageInputs(*state) : GasStageInputs::Conservative;
    const int rc=advanceGasTrial<TrialPolicy>(state,dt,end-dt,false,available)
        || TrialPolicy::commitInterval(state);
    const int diagnostics=TrialPolicy::complete(state);
    return rc || diagnostics;
}

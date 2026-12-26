#include "io/MultirateEvolution.H"
#include "gpu/Backend.H"
#include "DiagnosticsFoam.H"
#include <algorithm>
#include <exception>
#include <iostream>
#include <limits>

namespace chmt {
bool advanceCoupledWindow(Backend& backend,CpuMaterialDriver& material,const ModelConfig& model,
    const CouplingControls& controls,const CpuMaterialControls& materialControls,Real targetTime,
    bool retainStageGeometry,HostState& accepted,WindowEvolutionReport& report,std::string& error,WindowRadiation* radiation,bool publishHostState,
    bool forceFinalOutput,bool windowOutput) {
    report=WindowEvolutionReport{};
    try {
        const HostState& base=accepted;
        CouplingWindowController controller;
        if(!controller.begin(base.time,targetTime,base.commitSequence+1,controls,error))return false;
        const CouplingInterval interval=controller.interval();
        report.physicalOutput=CouplingWindowController::outputDue(interval,controls);
        const bool output=windowOutput || report.physicalOutput
            || (forceFinalOutput&&ugkp::gpu::reachedEventTime(interval.end,targetTime,interval.end-interval.begin));
        const bool radiate=radiation && ugkp::gpu::outputRelativeRadiationDue(controls.clock,controls.scheduleOrigin,
            base.radiationTime,interval.end,output);
        WallProgram program;
        CpuMaterialReport prediction;
        if(!material.predictWindowWall(base,interval,program,error,&prediction,true))return false;
        if(!beginGasWindow(backend,program,error))return false;
        Real gasTime=interval.begin;WindowTime gasElapsed{};
        bool materialInParent=false;

        if(!retainStageGeometry){
            if(radiate&&!radiation->prepareParent(backend,program,base,error))return false;
            if(!prepareGasWindow(backend,controls.gasMaxDt,error,false))return false;
        }
        MaterialBackend* bound=nullptr;
        const bool deferMaterial=retainStageGeometry||(radiate&&!gasWindowHasResidentRadiation(backend));
        if(!material.prepareImplicitParent(base,interval,materialControls,deferMaterial,bound,materialInParent,error)
            ||(bound&&!bindImplicitGasWindowMaterial(backend,*bound,materialInParent,error)))return false;
        if(!retainStageGeometry){
            GasMicroReport completed;
            if(!enqueuePreparedGasWindow(backend,error)||!collectGasWindow(backend,completed,error))return false;
            report.acceptedGasMicrosteps=completed.microSequence;
            report.nextGasDt=completed.nextGasDt;gasTime=completed.time;gasElapsed=completed.localTime;
            std::cout<<"CHMT_GAS window="<<interval.identity.sequence<<" microstep="<<completed.microSequence
                <<" time="<<completed.time<<" nextDt="<<completed.nextGasDt<<" execution=device_window"<<std::endl;
        } else while(gasElapsed<intervalDuration(interval)) {
            GasMicroReport micro;
            if(!advanceGasMicrostep(backend,controls.gasMaxDt,micro,error))return false;
            report.acceptedGasMicrosteps=micro.microSequence;
            report.nextGasDt=micro.nextGasDt;
            if(micro.microSequence%1000==0)std::cout<<"CHMT_GAS window="<<interval.identity.sequence
                <<" microstep="<<micro.microSequence<<" time="<<micro.time<<" nextDt="<<micro.nextGasDt<<std::endl;
            MicrostepGeometryReport geometry;geometry.microSequence=micro.microSequence;
            geometry.begin=gasTime;geometry.end=micro.time;
            if(!gasWindowStageGeometry(backend,geometry.gas,geometry.solid,error))return false;
            report.geometry.push_back(std::move(geometry));
            gasTime=micro.time;gasElapsed=micro.localTime;
        }


        HostState gasEndpoint;
        if(!(publishHostState?downloadGasWindow(backend,gasEndpoint,error):publishGasWindow(backend,gasEndpoint,error)))return false;
        const IntervalHistory& history=gasWindowHistory(backend);
        if(radiate){
            if(!radiation->advance(backend,program,gasEndpoint,error))return false;
            report.radiationInterval=gasEndpoint.radiationTime-base.radiationTime;
        }
        HostState candidate;CpuMaterialReport cpu;
        ++report.materialSolves;
        const auto materialRadiation=history.externalRadiationDevice();
        if(!material.finishImplicitParent(base,std::move(gasEndpoint),interval,materialControls,materialRadiation,
            materialInParent,candidate,cpu,error))return false;
        if(!base.solid.empty()&&cpu.exchangeFrames!=report.acceptedGasMicrosteps){
            error="implicit material window did not consume all accepted gas frames";return false;
        }
        if(model.physics.meshMotion.elastic){
            const auto height=[](const HostMesh& mesh,int f){
                return dot(mesh.faceCentres[f]-mesh.cellCentres[mesh.owner[f]],normalized(mesh.areaVectors[f]));
            };
            Real maxLayerChange=0,minVolumeRatio=std::numeric_limits<Real>::max();
            for(int f:base.surface.gasFace)if(f>=0){
                const Real h=height(candidate.gasMesh,f),old=height(base.gasMesh,f);
                if(!(h>0&&old>0)){error="nonpositive gas first-layer distance";return false;}
                maxLayerChange=std::max(maxLayerChange,absValue(h/old-1));
            }
            for(std::size_t c=0;c<base.solidMesh.volumes.size();++c)
                minVolumeRatio=std::min(minVolumeRatio,candidate.solidMesh.volumes[c]/base.solidMesh.volumes[c]);
            std::cout<<"CHMT_MECHANICS window="<<interval.identity.sequence
                <<" gpuPCGIterations="<<cpu.mechanicalIterations<<" relativeResidual="<<cpu.mechanicalResidual
                <<" maxFirstLayerRelativeChange="<<maxLayerChange
                <<" minSolidVolumeRatio="<<minVolumeRatio<<std::endl;
        }
        releaseGasWindowHistory(backend);
        if(!acceptCoupledWindow(backend,candidate,cpu.deviceCommit,report.nextGasDt,error,cpu.gasCorrection)
            ||!material.commitImplicitInventory(candidate,error))return false;
        const auto printRemoval=[&](const char* name,const MechanicalRemoval& removed){
            std::cout<<name<<" window="<<interval.identity.sequence
                <<" requestedKg="<<removed.requested<<" debrisKg="<<removed.dryMass()
                <<" poreKg="<<removed.poreMass()<<" energyJ="<<removed.energy
                <<" limitedCells="<<removed.limitedCells;
            for(int k=0;k<Nc;++k)std::cout<<" condensedKg"<<k<<'='<<removed.condensed[k];
            for(int s=0;s<Ns;++s)std::cout<<" poreKg"<<s<<'='<<removed.pore[s];
            std::cout<<std::endl;
        };
        if(model.physics.meshMotion.shearDetachment.timeScale>0)
            std::cout<<"CHMT_SHEAR_DETACHMENT window="<<interval.identity.sequence
                <<" releasedKg="<<cpu.strippedMass<<std::endl;
        if(model.physics.meshMotion.gasShear.rate>0)printRemoval("CHMT_GAS_SHEAR",cpu.shear);
        if(model.physics.meshMotion.particleErosion.referenceYield>0)printRemoval("CHMT_PARTICLE_EROSION",cpu.impact);
        std::cout<<"CHMT_IMPLICIT_WINDOW window="<<interval.identity.sequence
            <<" materialSteps="<<cpu.materialSteps<<" nonlinearIterations="<<cpu.implicitIterations
            <<" converged="<<cpu.implicitConverged<<" geometrySolves="<<cpu.geometrySolves
            <<" massResidualRatio="<<cpu.massResidual
            <<" cellEnergyResidualRatio="<<cpu.cellEnergyResidual<<" temperatureResidualRatio="<<cpu.temperatureResidual
            <<" radiationInterval="<<report.radiationInterval<<" radiationFaces="<<(radiate?materialRadiation.faces:0)
            <<" energyResidualRatio="<<cpu.thermalResidual<<" recessionVolume="<<cpu.recessionVolume
            <<" thermalExpansionVolume="<<cpu.thermalExpansionVolume<<" netSweptVolume="<<cpu.netSweptVolume<<" gclResidual="<<cpu.gclResidual<<" exchangeFrames="<<cpu.exchangeFrames
            <<" linearSolves="<<cpu.materialLinearSolves<<" linearIterations="<<cpu.materialLinearIterations
            <<" materialExecution="<<(materialInParent?"parent_graph":"continuation_graph");
        if(cpu.sweepProjected)
            std::cout<<" sweepProjectionPeak="<<cpu.sweepProjectionPeak
                <<" sweepProjectionL1="<<cpu.sweepProjectionL1<<" sweepProjectionSum="<<cpu.sweepProjectionSum
                <<" sweepPhysicalErrorPeak="<<cpu.sweepPhysicalErrorPeak<<" sweepPhysicalErrorL1="<<cpu.sweepPhysicalErrorL1;
        std::cout<<std::endl;
        accepted=std::move(candidate);error.clear();return true;
    } catch(const Foam::error&) {


        throw;
    } catch(const std::exception& exception) {
        error=std::string("single-pass multirate operation failed: ")+exception.what();
        return false;
    }
}
}

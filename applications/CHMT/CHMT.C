#include "Switch.H"
#include "FoamSolverScheme.H"
#include "../../common/HostMemory.H"
#include "DiagnosticsFoam.H"
#include "configuration/CouplingInput.H"
#include "ProgressLogging.H"
#include "PrecisionBuild.H"
#include "io/CoupledOutput.H"
#include "io/MultirateEvolution.H"
#include "io/CoupledRadiation.H"
#include "io/AcceptedOutputWriter.H"
#include "gpu/Backend.H"
#include "restart/Checkpoint.H"
#include <fstream>
#include <iostream>

int main(int argc,char** argv) {
    Foam::argList::noParallel();
    Foam::argList::addBoolOption("build-info","Print actual source/compiler/build identity.");
    Foam::argList::addBoolOption("check-input","Validate coupled input only; does not advance time.");
    Foam::FatalError.throwExceptions();Foam::FatalIOError.throwExceptions();
    try {
        Foam::argList args(argc,argv);
        if(args.optionFound("build-info")){std::cout<<CHMT_BUILD_MANIFEST_JSON<<'\n';return 0;}
        if(!args.checkRootCase())return 2;
        Foam::Time time(Foam::Time::controlDictName,args);
        (void)ugkp::solverControls::startupScheme(time);
        std::cout << "GPU precision=" << ugkp::precision::compiledBits
                  << " (fixed at startup)" << std::endl;
        const Foam::label progressLogInterval =
            ugkwp::logging::progressLogInterval(time.controlDict());
        Foam::IOdictionary properties(Foam::IOobject("chmtProperties",time.constant(),time,
            Foam::IOobject::MUST_READ,Foam::IOobject::NO_WRITE));
        chmt::io::CoupledCaseInput input;chmt::io::readCoupledCase(time,properties,input);
        Foam::label limitSstOutflow=0;
        ugkp::solverControls::startupScheme(time).read("gasTimeStep","limitSstOutflow",
            limitSstOutflow,"disabled",input.gasMesh->name());
        chmt::io::require(limitSstOutflow==0 || (limitSstOutflow==1 && input.model.physics.enableSst
            && input.gasNumerics.gasTimeIntegrator==1 && input.model.physics.wallModel.family==ugkwp::gaswall::WallFamily::LowRe),
            "gasTimeStep.limitSstOutflow must be 0 or 1 and needs Euler and lowRe SST when enabled");
        Foam::scalar maxDiffusionNumber=0;
        ugkp::solverControls::startupScheme(time).read("gasTimeStep","maxDiffusionNumber",
            maxDiffusionNumber,"disabled",input.gasMesh->name());
        chmt::io::require(std::isfinite(maxDiffusionNumber)&&maxDiffusionNumber>=0,
            "gasTimeStep.maxDiffusionNumber must be finite and nonnegative");
        if(maxDiffusionNumber>0){
            chmt::io::require(input.gasTime.adjustTimeStep&&input.gasTime.courantUpdateInterval==1,
                "diffusion time-step control needs adjustTimeStep yes and courantUpdateInterval 1");
            chmt::io::require(input.model.physics.wallModel.family!=ugkwp::gaswall::WallFamily::BoundaryLayer,
                "diffusion time-step control requires resolved lowRe walls");
        }
        std::cout<<"CHMT gas wall treatment="
            <<(input.model.physics.wallModel.family==ugkwp::gaswall::WallFamily::BoundaryLayer?"boundaryLayer":"lowRe")
            <<" layer model="<<(input.model.physics.wallModel.model==ugkwp::gaswall::BoundaryLayerModel::ConstantTransport?"constantTransport":
                input.model.physics.wallModel.model==ugkwp::gaswall::BoundaryLayerModel::EquilibriumOde?"equilibriumOde":"reactingSst")
            <<" equilibrium stress="<<(input.model.physics.wallModel.localStressCorrection?"localStress":"wallStress")<<'\n';
        const auto& dynamics=input.model.particlePhase.dynamics;
        if(input.model.physics.enableParticles)
            std::cout<<"Particle near-wall gas: model="<<dynamics.wallName()<<" drag="<<dynamics.wallDrag
                <<" turbulentDispersion="<<dynamics.dispersionName()
                <<" timeScaleConstant="<<dynamics.dispersionTimeScale<<" lift="<<dynamics.liftName()<<'\n';
        if(args.optionFound("check-input")) {
            std::cout<<"CHMT coupled input valid; shared GPU evolution was not executed.\n";return 0;
        }
        std::string error;
        Foam::fileName restart;
        if(time.controlDict().found("restartDirectory")){
            restart=chmt::io::text(time.controlDict(),"restartDirectory");
            if(!restart.isAbsolute())restart=time.path()/restart;
            chmt::io::require(chmt::readCheckpoint(restart,input.model,input.state,error),error);
            chmt::io::require(chmt::validateRuntimeState(input.model,input.state,error),error);

            for(auto& particle:input.state.particles)
                ugkp::thermal::normalizeParticleContactMechanicalEnergy(particle);
        }
        chmt::GasExecutionOptions options;
        options.adjustTimeStep=input.gasTime.adjustTimeStep;
        options.maxDiffusionNumber=maxDiffusionNumber;
        options.limitSstOutflow=limitSstOutflow!=0;
        options.fixedDeltaT=time.controlDict().lookup<Foam::scalar>("deltaT");
        options.fluxScheme=input.gasNumerics.gasFluxScheme;options.reconstruction=input.gasNumerics.gasReconstruction;
        options.limiter=input.gasNumerics.gasLimiter;options.timeIntegrator=input.gasNumerics.gasTimeIntegrator;
        options.turbulenceModel=input.model.physics.enableSst?3:0;
        options.courantUpdateInterval=input.gasTime.courantUpdateInterval;
        options.maximumTimeStepGrowth=input.gasTime.maximumTimeStepGrowth;
        chmt::io::require(options.courantUpdateInterval>0&&std::isfinite(options.maximumTimeStepGrowth)
            &&options.maximumTimeStepGrowth>=1,"invalid gas Courant scheduling");
        std::unique_ptr<chmt::Backend,void(*)(chmt::Backend*)> backend(
            chmt::createBackend(input.model,input.gasModel,input.gasMechanism,options,input.state,error),chmt::destroyBackend);
        chmt::io::require(bool(backend),error);
        auto backendSink=ugkp::diagnostics::makeFoamSink();
        backendSink.fatal=[](void*,const ugkp::diagnostics::Record& record,const ugkp::diagnostics::SourceDescriptor* site) {
            throw std::runtime_error(ugkp::diagnostics::formatRecord(record,site));
        };
        chmt::setDiagnosticsSink(*backend,backendSink);


        const auto& erosion=input.model.physics.meshMotion.particleErosion;
        if(erosion.referenceYield>0){
            std::cout<<"CHMT_IMPACT_LAW velocityExponent="<<erosion.velocityExponent
                <<" diameterExponent="<<erosion.diameterExponent;
            if(erosion.model==ugkp::thermal::ParticleErosionModel::cuttingDeformation)
                std::cout<<" model=cuttingDeformation cuttingVelocityExponent="<<erosion.cuttingVelocityExponent
                    <<" yieldRatio30="<<erosion.yieldRatio30;
            else std::cout<<" model=Oka hardnessGPa="<<erosion.hardnessGPa
                <<" angleExponent1="<<erosion.angleExponent1<<" angleExponent2="<<erosion.angleExponent2;
            std::cout<<std::endl;
        }
        std::cout<<"CHMT_TIME_CONTROL adjustTimeStep="<<options.adjustTimeStep
            <<" deltaT="<<options.fixedDeltaT<<" source=system/controlDict readOnce=1"<<std::endl;
        std::cout<<"CHMT_SOLVER_CONTROLS gasMinDt="<<input.model.physics.minDt
            <<" gasMaxDt="<<input.model.physics.maxDt<<" gasMaxCo="<<input.model.physics.cfl
            <<" materialMaxSubstep="<<input.material.maxSubstep
            <<" materialMaxSubsteps="<<input.material.maxSubsteps
            <<" materialNonlinearMaxIterations="<<input.material.nonlinearMaxIterations
            <<" materialNonlinearRelativeTolerance="<<input.material.nonlinearRelativeTolerance
            <<" materialEnergyAbsoluteTolerance="<<input.material.energyAbsoluteTolerance
            <<" materialEnergyRelativeTolerance="<<input.material.energyRelativeTolerance
            <<" materialLinearMaxIterations="<<input.material.linearMaxIterations
            <<" materialLinearEnergyBudgetFraction="<<input.material.linearEnergyBudgetFraction
            <<" thermoMaximumIterations="<<input.model.physics.numerics.thermoMaximumIterations
            <<" reconstructionMaximumIterations="<<input.model.physics.numerics.reconstructionMaximumIterations
            <<" surfaceCompositionMaximumIterations="<<input.model.physics.numerics.surface.compositionMaximumIterations
            <<" surfaceThermalMaximumIterations="<<input.model.physics.numerics.surface.thermalMaximumIterations
            <<" meshMaximumIterations="<<input.model.physics.numerics.meshMotion.maximumIterations
            <<" particlesActive="<<input.model.physics.enableParticles
            <<" finiteContactMaximumIterations="<<input.model.particleNumerics.finiteContactMaximumIterations
            <<" packingIterations="<<input.model.particleNumerics.packingIterations
            <<" maxFaceWalkHops="<<input.model.particlePhase.maxFaceWalkHops
            <<" contactNonlinearIterations="<<input.model.particleContact.nonlinearIterations
            <<std::endl;
        chmt::CpuMaterialDriver material(input.model,input.solidMesh.get(),&input.gasMechanism);
        std::unique_ptr<chmt::CoupledRadiation> radiation;
        if(input.coupling.clock.radiationPeriod>0)
            radiation.reset(new chmt::CoupledRadiation(time,*input.gasMesh,input.model,input.state));
        if(radiation&&!restart.empty()){
            radiation->readWarmStart((restart/"domWarmStart.bin").c_str());
        }
        const bool physicalOutput=input.coupling.clock.outputPeriod>0;
        std::cout<<"CHMT_COUPLING_CLOCK outputPeriod="<<input.coupling.clock.outputPeriod
            <<" contactPeriod="<<input.coupling.clock.contactPeriod
            <<" radiationPeriod="<<input.coupling.clock.radiationPeriod<<std::endl;
        const chmt::Real end=time.controlDict().lookup<Foam::scalar>("endTime");
        const Foam::fileName directory=time.path()/chmt::io::text(time.controlDict(),"outputDirectory","chmtOutput");
        namespace fs=std::filesystem;
        const fs::path outputPath(directory.c_str());
        std::error_code ec;
        fs::create_directories(outputPath,ec);
        chmt::io::require(!ec,"cannot open coupled output directory "+outputPath.string()+": "+ec.message());
        std::optional<std::uint64_t> resumedStep;
        if(!restart.empty()&&fs::equivalent(fs::path(restart.c_str()),
            outputPath/("checkpoint-"+std::to_string(input.state.acceptedSteps)),ec))
            resumedStep=input.state.acceptedSteps;
        const auto& outputControls=time.controlDict();
        const auto diagnosticInterval=outputControls.lookupOrDefault<Foam::label>("diagnosticInterval",1);
        const auto fieldInterval=outputControls.lookupOrDefault<Foam::label>("fieldInterval",1);
        const auto checkpointInterval=outputControls.lookupOrDefault<Foam::label>("checkpointInterval",1);
        chmt::io::require(diagnosticInterval>=0&&fieldInterval>=0&&checkpointInterval>=0,"output strides must be nonnegative");
        const bool writeInitial=chmt::io::flag(outputControls,"writeInitial",true);
        const bool writeFinal=chmt::io::flag(outputControls,"writeFinal",true);
        chmt::io::AcceptedOutputWriter output(directory.c_str(),resumedStep,input.model,ugkp::diagnostics::makeFoamSink());
        const auto selection=[&](std::uint64_t step,bool force){
            const auto due=[&](Foam::label interval){return force||(interval>0&&step%interval==0);};
            return chmt::io::OutputSelection{due(diagnosticInterval),due(fieldInterval),due(checkpointInterval)};
        };
        const auto publish=[&](chmt::io::OutputSelection choice,double radiationInterval=0,double heatInterval=0){
            output.submit(choice,*backend,material,input.state,radiation.get(),radiationInterval,heatInterval);
        };
        try {
        if(writeInitial||(writeFinal&&input.state.time>=end))publish(selection(input.state.acceptedSteps,true));
        while(input.state.time<end){
            output.collectReady();
            auto choice=physicalOutput?chmt::io::OutputSelection{}:selection(input.state.acceptedSteps+1,false);
            chmt::WindowEvolutionReport report;
            const auto windowStart=input.state.time;
            chmt::io::require(chmt::advanceCoupledWindow(*backend,material,input.model,input.coupling,input.material,end,false,input.state,report,error,
                radiation.get(),false,writeFinal,choice.summary||choice.fields||choice.checkpoint),error);
            if(report.physicalOutput)
                choice=selection(chmt::CouplingWindowController::outputIndex(input.state.time,input.coupling),false);
            publish(writeFinal&&input.state.time>=end?selection(input.state.acceptedSteps,true):choice,report.radiationInterval,input.state.time-windowStart);
            if
            (
                ugkwp::logging::progressLogDue
                (
                    input.state.acceptedSteps,
                    progressLogInterval
                )
            )
            {
                std::cout << "CHMT_REPRO step=" << input.state.acceptedSteps
                    << " time=" << input.state.time
                    << " radiationTime=" << input.state.radiationTime
                    << " gasMicrosteps=" << report.acceptedGasMicrosteps
                    << " materialSolves=" << report.materialSolves << std::endl;
            }
        }
        } catch(...) {

            try {
                auto secondary=output.collect();
                if(secondary.hasFatal){
                    const auto* source=ugkp::diagnostics::findSource(secondary,secondary.fatal.sourceSiteId);
                    Foam::SeriousError<<ugkp::diagnostics::formatRecord(secondary.fatal,source).c_str()<<Foam::endl;
                    secondary.hasFatal=false;
                }
                ugkp::diagnostics::dispatch(secondary,ugkp::diagnostics::makeFoamSink());
            } catch(const std::exception& secondary) {
                Foam::SeriousError<<secondary.what()<<Foam::endl;
            }
            throw;
        }
        output.finish();
        if(options.limitSstOutflow) {
            unsigned long long counts[2]{};
            chmt::io::require(chmt::readSstOutflowCounts(*backend,counts,error),error);
            std::cout<<"CHMT_SST_OUTFLOW_LIMIT kCellUpdates="<<counts[0]
                     <<" omegaCellUpdates="<<counts[1]<<std::endl;
        }
        return 0;
    } catch(const Foam::error& error) {
        Foam::SeriousError<<"CHMT OpenFOAM input failure: "<<error<<Foam::endl;return 2;
    } catch(const std::exception& error) {
        std::cerr<<"CHMT failed: "<<error.what()<<'\n';return 2;
    }
}

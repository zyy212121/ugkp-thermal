#include "../gasShared/FoamGasIncludes.H"
#include "FoamPhysicalAdvanceTime.H"
#include "FoamParticleSolverControls.H"
#include "FoamParticleDiameterDistribution.H"
#include "gpu/GpuDragModel.H"

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    ugkp::gpu::PhysicalAdvanceTime runTime(Time::controlDictName,args);
    const char* applicationDescription =
        "gasUGKP: weighted-parcel configurable-block dynamic-heavy resident CUDA solver";
    #include "../gasShared/openGasCase.H"
    #include "readParticleConfiguration.H"
    #include "../gasShared/initialiseGasCase.H"
    #include "initialiseParticles.H"

    const auto gasTimeStepControls=ugkp::solverControls::physicalGasTimeControls(
        runTime,mesh.name(),gasTurbulenceModel==3,sstWallTreatment,boundaryLayerInput.model()==2);
    auto advance = [&](auto& resident, bool pureGas, auto snapshot)
    {
        const auto advanceControls=runTime.advanceControls(gasTimeStepControls);
        resident.configureAdvance(runTime.initialAdvance(advanceControls),pureGas);
        bool advancePending=false;
        while (runTime.run())
        {
            const auto request=runTime.advanceBoundary(advanceControls,progressLogInterval);
            if(!advancePending)resident.enqueueAdvance(request);
            const auto completed=resident.collectAdvance(&runTime);advancePending=false;
            runTime.publishAdvance(completed);

            if
            (
                ugkwp::logging::progressLogDue
                (
                    runTime.timeIndex(),
                    progressLogInterval
                )
            )
            {
                ugkwp::logging::writeProgressLog(runTime);
            }

            if (runTime.writeTime())
            {
                ugkp::gpu::writeGasOutput(runTime,false,snapshot,[&]{
                    resident.enqueueAdvance(runTime.advanceBoundary(advanceControls,progressLogInterval));
                    advancePending=true;
                },[]{return true;});
            }
        }
    };
    if (gpuScheduling.pureGasOnly)
    {
        GpuGasResidentSolver resident;
        initialiseGas(resident);
        advance(resident,true,[&]{
            resident.downloadToHostMirror(runTime,rho,rhoU,rhoE,U,p,Tgas);
            resident.downloadSharedGasSpecies(sharedGasModel,rho);
            resident.writeBoundaryLayerDiagnostics(boundaryLayerInput,runTime);
            ugkp::gpu::mirrorGasTurbulence(resident,runTime,gasTurbulenceModel,k,omega,nut);
            return []{};
        });
        if (sharedGasModel.active()) Info<< "End" << nl;
        return 0;
    }

    GpuParticleResidentSolver resident;
    initialiseGasParticles(resident);
    advance(resident,false,[&]{
        resident.downloadToHostMirror(runTime,rho,rhoU,rhoE,U,p,Tgas,epsS,rhoUs,rhoEs,rhoDs,rhoHp,Us,theta,Tp,dMeanCell,runTime.value());
        resident.downloadSharedGasSpecies(sharedGasModel,rho);
        ugkp::gpu::mirrorGasTurbulence(resident,runTime,gasTurbulenceModel,k,omega,nut);
        return resident.prepareParticleRestartMirror(runTime);
    });
    return 0;
}

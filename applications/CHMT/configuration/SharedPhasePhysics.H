#pragma once
#include "configuration/ModelIO.H"
#include "FoamParticleMaterial.H"
#include "FoamParticleGasDynamics.H"
#include "FoamMomentumTransportInput.H"
#include "../../../common/gasBoundary/FoamWallTreatments.H"
namespace chmt { namespace io {
inline void readSharedPhasePhysics(ModelConfig& m,const Foam::dictionary& momentum,
    const Foam::dictionary& particles,bool particlesEnabled,const Foam::fvMesh& mesh) {
    auto& p=m.physics;p.enableParticles=particlesEnabled;
    p.enableSst=text(momentum,"simulationType","laminar")=="RAS"
        && ugkp::solverControls::rasModel(momentum.subOrEmptyDict("RAS"),"kOmegaSST")=="kOmegaSST";
            if (momentum.found("RAS")) {
                const auto ras=momentum.subDict("RAS");
                const auto a=ras.subOrEmptyDict("kOmegaSSTCoeffs");
                p.sst.turbulentPrandtl=readPhysical(ras,"turbulentPrandtl",p.sst.turbulentPrandtl);
                p.sst.turbulentSchmidt=readPhysical(ras,"turbulentSchmidt",p.sst.turbulentSchmidt);
                m.gasWalls=Foam::readWallTreatments(a,mesh,p.enableSst);
                p.wallModel.family=m.gasWalls.aggregate;
                p.sst.wallKappa=readPhysical(a,"wallKappa",p.sst.wallKappa);
                p.sst.wallE=readPhysical(a,"wallE",p.sst.wallE);
                p.sst.wallCmu=readPhysical(a,"wallCmu",p.sst.wallCmu);
                require(p.sst.wallKappa>0 && p.sst.wallE>0 && p.sst.wallCmu>0,"invalid SST wall coefficients");
                if(a.found("boundaryLayer")){

                    const auto& layer=a.subDict("boundaryLayer");auto& wall=p.wallModel;
                    const auto model=text(layer,"model","reactingSst");

                    require(model=="constantTransport"||model=="finiteRate"||model=="reactingSst"||model=="equilibriumOde","unknown sst.boundaryLayer.model: "+model);
                    wall.model=model=="constantTransport"?ugkwp::gaswall::BoundaryLayerModel::ConstantTransport:
                        model=="equilibriumOde"?ugkwp::gaswall::BoundaryLayerModel::EquilibriumOde:ugkwp::gaswall::BoundaryLayerModel::ReactingSst;
                    const auto stress=text(layer,"equilibriumStressClosure","localStress");
                    require(stress=="wallStress"||stress=="localStress","unknown equilibriumStressClosure: "+stress);
                    wall.localStressCorrection=stress=="localStress";
                    const auto matching=text(layer,"equilibriumMatching","rayMidpoint");
                    require(matching=="rayMidpoint"||matching=="firstLayerInterface",
                        "unknown equilibriumMatching: "+matching);
                    require(!layer.found("equilibriumMatching")||model=="equilibriumOde",
                        "equilibriumMatching requires equilibriumOde");
                    wall.firstLayerInterface=matching=="firstLayerInterface";
                    p.wallWorkspaceSlots=layer.lookupOrDefault<Foam::label>("workspaceSlots",p.wallWorkspaceSlots);
                }
                auto& t = p.sst;
                ugkp::solverControls::readSstCoefficients(a,t);
                t.turbulentPrandtl=readPhysical(a,"turbulentPrandtl",t.turbulentPrandtl);
                t.turbulentSchmidt=readPhysical(a,"turbulentSchmidt",t.turbulentSchmidt);
            }
            if (p.enableParticles) {
                const auto& a=particles;
                const auto phase=Foam::readParticlePhaseInput(a);
                auto& t=m.particlePhase;
                t.randomSeed=std::stoull(text(a,"gpuResidentRandomSeed","1"));
#define CHMT_PARTICLE_NUMBER(name) t.name=readPhysical(a,#name,t.name)
                t.injectionParcelMass=phase.injectionMass;
                t.rhoSolid=phase.density;t.diameter=phase.diameter;
                t.dn=Foam::readParticleDiameterShape(a);
                t.minimumDiameter=readPhysical(a,"dMin",t.minimumDiameter);t.maximumDiameter=readPhysical(a,"dMax",t.maximumDiameter);
                t.minimumTemperature=phase.minTemperature;t.maximumTemperature=phase.maxTemperature;
                t.minimumSolidFraction=readPhysical(a,"epsSMin",t.minimumSolidFraction);
                t.minimumTheta=readPhysical(a,"thetaMin",t.minimumTheta);CHMT_PARTICLE_NUMBER(collisionalRestitution);
                CHMT_PARTICLE_NUMBER(pressureKickFraction);CHMT_PARTICLE_NUMBER(packingFraction);
#undef CHMT_PARTICLE_NUMBER
                t.solveTemperature=phase.transport;
                t.collisionalPressure=flag(a,"collisionalPressure",t.collisionalPressure);
                t.packingPressure=flag(a,"packingPressure",t.packingPressure);
                const auto drag=Foam::GpuDragModel::New(a);
                t.dragModel=drag->modelId();
                t.dynamics=Foam::readParticleGasDynamics(a);
                require(!t.dynamics.dispersion || p.enableSst,
                    "particle turbulent dispersion requires kOmegaSST");
                require(!t.dynamics.lift || t.dragModel!=ugkp::exchange::none,
                    "particleForces.lift saffmanMei requires an active dragModel");
                t.dragResidualRe=drag->residualRe();
                t.heatTransferModel=phase.heatId;
                auto& w=m.particleContact;
                const auto contactProperties=a.subOrEmptyDict("gpuResidentStuckModel");
                w.model=Foam::readWallInteractionModel(a,contactProperties);
                {
                    const auto& c=contactProperties;
#define CHMT_CONTACT_NUMBER(name) w.name=readPhysical(c,#name,w.name)
                    CHMT_CONTACT_NUMBER(acceptanceCoverage);
                    p.meshMotion.shearDetachment=Foam::readShearDetachment(c);
                    CHMT_CONTACT_NUMBER(contactAngleDegree);
                    const ugkwp::ParticleCaloric law;
                    w.solidDensity=t.rhoSolid;
                    w.solidSpecificHeat=law.solidCp;
                    w.meltingTemperature=law.meltingTemperature;
                    w.mushyRange=law.mushyRange;
                    w.latentHeat=law.latentHeat;
                    CHMT_CONTACT_NUMBER(solidThermalConductivity);
                    w.interfaceResistance=readPhysical(c,"interfaceThermalResistance",w.interfaceResistance);
#undef CHMT_CONTACT_NUMBER
                    w.heatTransfer=flag(c,"heatTransfer",false);
                    w.wallTransientResistance=flag(c,"wallTransientResistance",w.wallTransientResistance);
                }
            }

    p.wallModel.enableSst=p.enableSst;
    p.wallModel.turbulentPrandtl=p.sst.turbulentPrandtl;
    p.wallModel.turbulentSchmidt=p.sst.turbulentSchmidt;
}
}}

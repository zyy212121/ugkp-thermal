#pragma once
#include "configuration/ModelIO.H"
#include "FoamParticleMaterial.H"
#include "FoamParticleGasDynamics.H"
#include "FoamMomentumTransportInput.H"
namespace chmt { namespace io {
inline void readSharedPhasePhysics(ModelConfig& m,const Foam::dictionary& momentum,
    const Foam::dictionary& particles,bool particlesEnabled) {
    auto& p=m.physics;p.enableParticles=particlesEnabled;
    p.enableSst=text(momentum,"simulationType","laminar")=="RAS"
        && ugkp::solverControls::rasModel(momentum.subOrEmptyDict("RAS"),"kOmegaSST")=="kOmegaSST";
            if (momentum.found("RAS")) {
                const auto ras=momentum.subDict("RAS");
                const auto a=ras.subOrEmptyDict("kOmegaSSTCoeffs");
                p.sst.turbulentPrandtl=readPhysical(ras,"turbulentPrandtl",p.sst.turbulentPrandtl);
                p.sst.turbulentSchmidt=readPhysical(ras,"turbulentSchmidt",p.sst.turbulentSchmidt);
                const auto family=text(a,"wallTreatment","lowRe");
                require(family=="boundaryLayer"||family=="lowRe","unsupported CHMT sst.wallTreatment: "+family);
                p.wallModel.family=family=="boundaryLayer"?ugkwp::gaswall::WallFamily::BoundaryLayer:ugkwp::gaswall::WallFamily::LowRe;
                if(a.found("boundaryLayer")){

                    const auto& layer=a.subDict("boundaryLayer");auto& wall=p.wallModel;
                    const auto model=text(layer,"model","reactingSst");

                    require(model=="constantTransport"||model=="finiteRate"||model=="reactingSst"||model=="equilibriumOde","unknown sst.boundaryLayer.model: "+model);
                    wall.model=model=="constantTransport"?ugkwp::gaswall::BoundaryLayerModel::ConstantTransport:
                        model=="equilibriumOde"?ugkwp::gaswall::BoundaryLayerModel::EquilibriumOde:ugkwp::gaswall::BoundaryLayerModel::ReactingSst;
                    const auto stress=text(layer,"equilibriumStressClosure","localStress");
                    require(stress=="wallStress"||stress=="localStress","unknown equilibriumStressClosure: "+stress);
                    wall.localStressCorrection=stress=="localStress";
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
                    w.sommerfeldThreshold=Foam::readSommerfeldThreshold(c,w.sommerfeldThreshold);CHMT_CONTACT_NUMBER(maximumCoverage);
                    CHMT_CONTACT_NUMBER(acceptanceCoverage);
                    // Enabling either the erosion model or collision damage never enables stripping.
                    const auto strip=c.subOrEmptyDict("shearDetachment");
                    if(flag(strip,"enabled",false)){
                        auto& law=p.meshMotion.shearDetachment;
                        law.criticalStress=readNumber(strip,"criticalShearStress");
                        law.timeScale=readNumber(strip,"timeScale");
                        law.exponent=readNumber(strip,"exponent",1);
                        require(finite(law.criticalStress)&&law.criticalStress>0&&finite(law.timeScale)&&law.timeScale>0
                            &&finite(law.exponent)&&law.exponent>0,
                            "shearDetachment requires positive criticalShearStress [Pa], timeScale [s] and exponent");
                    }
                    CHMT_CONTACT_NUMBER(depositionHeatTransferEfficiency);CHMT_CONTACT_NUMBER(reflectionHeatTransferEfficiency);
                    w.adhesionEnergyScale=Foam::readAdhesionEnergyScale(c,w.adhesionEnergyScale);CHMT_CONTACT_NUMBER(contactAngleDegree);
                    const ugkwp::ParticleCaloric law;
                    w.solidDensity=t.rhoSolid;
                    w.solidSpecificHeat=law.solidCp;
                    w.meltingTemperature=law.meltingTemperature;
                    w.mushyRange=law.mushyRange;
                    w.latentHeat=law.latentHeat;
                    CHMT_CONTACT_NUMBER(solidThermalConductivity);
                    CHMT_CONTACT_NUMBER(pinningThicknessFraction);w.interfaceResistance=readPhysical(c,"interfaceThermalResistance",w.interfaceResistance);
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

#include "GpuSchedulingConfiguration.H"
#include "FoamParticleInjectionVelocity.H"
#ifndef CHMT_CONFIGURATION_COUPLINGINPUT_H
#define CHMT_CONFIGURATION_COUPLINGINPUT_H
#include "configuration/MultirateIO.H"
#include "core/InitialParticleSampling.H"
#include "configuration/SharedPhasePhysics.H"
#include "configuration/SharedInputLayout.H"
#include "configuration/SolverControls.H"
#include "../../../common/FoamGasSolverControls.H"
#include "io/MeshIO.H"
#include "gpu/StateValidation.H"
#include "configuration/InputValidation.H"
#include "configuration/SolidMechanicsIO.H"
#include "../../../common/gasTransport/GasNumericsIO.H"
#include "../../../common/FoamGasNumericsControls.H"
#include "../../../common/gasTransport/GasMechanismIO.H"
#include "OStringStream.H"
#include "uniformDimensionedFields.H"
#include "../../../common/gasTransport/FoamMolecularTransportIO.H"
#include <memory>
#include "../../../common/thermal/ThermalCouplingSchedule.H"
namespace chmt {
void fitGasWindowBlocks(ugkp::gpu::WorkPlan&,bool);
void fitMaterialBlocks(ugkp::gpu::WorkPlan&);
void fitMechanicalBlocks(ugkp::gpu::WorkPlan&);
namespace io {
struct CoupledCaseInput {
    ugkwp::GasModelConfiguration gasModel;
    ugkwp::GasMechanismConfiguration gasMechanism;
    Foam::GasNumericsConfiguration gasNumerics;
    ModelConfig model;
    HostState state;
    ugkp::solverControls::GasTimeStepControls gasTime;
    CouplingControls coupling;
    CpuMaterialControls material;
    std::unique_ptr<Foam::fvMesh> gasMesh,solidMesh;
};

// Layer slots [0,n) are driven by the material surface. Remaining layer
// slots use the gas patch state (including adiabatic and moving walls).
inline void bindWallSurfaces(ModelConfig& model,HostState& state)
{
    using ugkwp::gaswall::WallFamily;
    auto& selection=model.gasWalls;
    auto& surface=state.surface;
    model.layerSurfaces.clear();
    surface.wallTreatment.assign(surface.gasFace.size(),int(WallFamily::LowRe));
    std::vector<int> layers;
    for(std::size_t i=0;i<surface.gasFace.size();++i) {
        const int face=surface.gasFace[i];
        if(face<0 || selection.boundary.empty())continue;
        const auto family=selection.at(face);
        require(int(family)>=0,"coupling requires a physical gas wall");
        surface.wallTreatment[i]=int(family);
        if(family!=WallFamily::BoundaryLayer)continue;
        layers.push_back(face);
        model.layerSurfaces.push_back(int(i));
    }
    model.physics.coupleLayer=!layers.empty();
    for(int face:selection.layerFaces)
        if(state.gasMesh.boundaryKind.at(face)!=BoundaryKind::Interface)layers.push_back(face);
    require(layers.size()==selection.layerFaces.size(),"incomplete gas wall to material surface map");
    selection.layerFaces.swap(layers);
    Foam::Info<<"GAS_WALL layerFaces="<<int(selection.layerFaces.size())
        <<" coupledLayerFaces="<<int(model.layerSurfaces.size())
        <<" couplingFaces="<<int(surface.gasFace.size())<<Foam::nl;
}

inline void readCoupledCase(Foam::Time& time,const Foam::dictionary& d,CoupledCaseInput& out) {
    CoupledCaseInput candidate;
    Foam::IOdictionary gasProperties(Foam::IOobject("gasModelProperties",time.constant(),time,
        Foam::IOobject::MUST_READ,Foam::IOobject::NO_WRITE));
    Foam::IOdictionary solidProperties(Foam::IOobject("solidRegionProperties",time.constant(),time,
        Foam::IOobject::MUST_READ,Foam::IOobject::NO_WRITE,false));
    const auto& sharedCoupling=solidProperties.subDict("solidThermalCoupling");
    require(!sharedCoupling.found("solidSolidInterfaces",false,false)
        && text(sharedCoupling,"mapping","oneToOneConformal")=="oneToOneConformal",
        "CHMT requires oneToOneConformal gas-solid coupledInterfaces");
    const Foam::word gasRegion(text(sharedCoupling,"gasRegion",text(d,"gasRegion",Foam::polyMesh::defaultRegion)));
    const Foam::word solidRegion(sharedCoupling.found("solidRegion")?text(sharedCoupling,"solidRegion"):text(d,"solidRegion"));

    candidate.gasMesh.reset(new Foam::fvMesh(Foam::IOobject(gasRegion,time.timeName(),time,Foam::IOobject::MUST_READ)));
    candidate.solidMesh.reset(new Foam::fvMesh(Foam::IOobject(solidRegion,time.timeName(),time,Foam::IOobject::MUST_READ)));
    const auto interfaces=Foam::gpuThermal::readCoupledInterfaces(sharedCoupling,*candidate.gasMesh);
    const auto solidPatchIds=interfaces.patchIds(*candidate.solidMesh,Foam::gpuThermal::CoupledInterfaces::Side::solid);
    const auto& surface=d.found("surface",false,false)?d.subDict("surface"):Foam::dictionary::null;
    ugkp::solverControls::applyGasSolverControlOverrides(gasProperties,time,gasRegion);
    Foam::OStringStream expanded;expanded.precision(std::numeric_limits<double>::max_digits10);
    gasProperties.Foam::dictionary::write(expanded,false);
    candidate.gasModel=ugkwp::parseGasModelProperties(expanded.str());
    ugkp::solverControls::reportGasSolverControls(candidate.gasModel,time,gasRegion);
    if(candidate.gasModel.mode==ugkwp::GasMode::SingleLegacy)
        throw std::runtime_error("CHMT requires named species. Use mixtureFrozen (also for N=1) or mixtureChemistry.");

    candidate.model=readModel(d,candidate.gasModel);
    readSolidMechanics(d,*candidate.solidMesh,candidate.model);
    Foam::uniformDimensionedVectorField gravityField
    (
        Foam::IOobject("g",time.constant(),time,Foam::IOobject::READ_IF_PRESENT,Foam::IOobject::NO_WRITE,false),
        Foam::dimensionedVector("g",Foam::dimAcceleration,Foam::vector::zero)
    );
    using GravityScalar=decltype(candidate.model.physics.gravity.x);
    candidate.model.physics.gravity={
        GravityScalar(gravityField.value().x()),
        GravityScalar(gravityField.value().y()),
        GravityScalar(gravityField.value().z())};
    Foam::IOdictionary fluidProperties(regionalInputObject("fluidProperties",time,*candidate.gasMesh,Foam::IOobject::MUST_READ));
    const auto& fluidMixture=fluidProperties.subDict("mixture");
    const auto& fluidTransport=fluidMixture.subDict("transport");
    const auto transport=Foam::readFoamMolecularTransport
        (time,*candidate.gasMesh,fluidProperties,candidate.gasModel.speciesNames);
    ugkwp::validateTransportMolarMasses(transport,candidate.gasModel.species);
    candidate.model.physics.gasViscosity=Foam::gasViscosityInput(fluidTransport,transport);
    if(fluidTransport.found("kappa"))candidate.model.physics.gasConductivity=readPhysical(fluidTransport,"kappa");
    else if(d.found("gasConductivity"))candidate.model.physics.gasConductivity=readPhysical(d,"gasConductivity");
    else{
        require(transport.model==ugkwp::MolecularViscosityModel::Constant,
            "CHMT variable viscosity requires explicit kappa or gasConductivity for the reference conductivity");
        const auto prandtl=readPhysical(fluidTransport,"Pr");
        require(std::isfinite(prandtl)&&prandtl>0,"fluid transport requires positive Pr");
        candidate.model.physics.gasConductivity=candidate.model.physics.gasViscosity
            *readPhysical(fluidMixture.subDict("thermodynamics"),"Cp")/prandtl;
    }
    require(std::isfinite(candidate.model.physics.gasViscosity)&&candidate.model.physics.gasViscosity>=0
        &&std::isfinite(candidate.model.physics.gasConductivity)&&candidate.model.physics.gasConductivity>=0,
        "fluid transport requires finite nonnegative viscosity and conductivity");


    Foam::IOdictionary scheduling(Foam::IOobject("schedulingProperties",time.constant(),time,
        Foam::IOobject::MUST_READ,Foam::IOobject::NO_WRITE,false));
    const auto plan=Foam::readGpuSchedulingConfiguration(scheduling);
    auto& work=ugkp::gpu::workPlan();
    Foam::IOdictionary particlePhysics(Foam::IOobject("particleProperties",time.constant(),time,
        plan.pureGasOnly ? Foam::IOobject::READ_IF_PRESENT : Foam::IOobject::MUST_READ,
        Foam::IOobject::NO_WRITE,false));
    normalizeParticleInput(particlePhysics);
    const auto momentumInput=ugkp::solverControls::readMomentumTransport(time,*candidate.gasMesh,fluidProperties,&d);
    readSharedPhasePhysics(candidate.model,momentumInput,particlePhysics,!plan.pureGasOnly,*candidate.gasMesh);
    if(candidate.model.physics.enableGas)fitGasWindowBlocks(work,candidate.model.physics.enableSst);
    ugkp::gpu::fitGeometryBlocks(work);


    auto& particlePlan=candidate.model.particlePhase;
    particlePlan.capacity=plan.particleCapacity;
    particlePlan.maxFaceWalkHops=plan.maxFaceWalkHops;
    particlePlan.csrCellLocalPath=plan.csrCellLocalPath;
    particlePlan.heavyReductionMode=int(plan.heavyReductionMode);
    particlePlan.particleBlockThreads=plan.particleBlockThreads;
    particlePlan.reductionBlockThreads=plan.reductionBlockThreads;
    particlePlan.warpAggregatedBinning=plan.warpAggregatedBinning;

    readModelSolverControls(candidate.model,time,gasRegion,solidRegion,candidate.gasTime);
    {
        auto& p=candidate.model.physics;
        p.gasViscosityModel=transport.model;p.gasTransportFingerprint=transport.hash;
        p.gasViscositySpecies=int(transport.species.size());
        p.gasTransportCoefficients=transport.coefficients;
        p.gasPowerLawEnabled=!transport.diffusion.empty();
        for(std::size_t j=0;j<transport.diffusion.size();++j)p.gasPowerLaw[j]=transport.diffusion[j];
        if(p.gasViscositySpecies>Ns)throw std::runtime_error("transport species exceed CHMT species count");
        for(int s=0;s<p.gasViscositySpecies;++s)p.gasSutherland[s]=transport.species[s];
        for(std::size_t i=0;i<transport.massRatioQuarter.size();++i){
            p.gasMassRatioQuarter[i]=transport.massRatioQuarter[i];p.gasWilkeDenominator[i]=transport.wilkeDenominator[i];
        }
    }
    if(candidate.gasModel.mode==ugkwp::GasMode::MixtureChemistry){
        const auto mechanism=ugkwp::resolveGasMechanismPath(candidate.gasModel,std::string(time.path()/time.constant()));
        candidate.gasMechanism=ugkwp::readGasMechanismProperties<Ns>(mechanism,
            candidate.gasModel.thermoView<Ns>(),candidate.gasModel.phase,candidate.gasModel.speciesNames);
        candidate.model.physics.gasMechanismFingerprint=candidate.gasMechanism.mechanismHash;
        candidate.model.gasMechanismSourceSha256=candidate.gasMechanism.sourceSha256;
    }
    candidate.gasNumerics=Foam::readGasNumericsConfiguration(ugkp::solverControls::readGasNumericsDictionary(time,gasRegion));
    auto& state=candidate.state;state.time=time.value();state.radiationTime=state.time;
    state.gasMesh=importMesh(*candidate.gasMesh,solidProperties,interfaces.fluidPatchIds);
    state.solidMesh=importMesh(*candidate.solidMesh,
        solidProperties.found("solidBoundaries")?solidProperties.subDict("solidBoundaries"):solidProperties,solidPatchIds);
    Foam::volScalarField inletSolidFraction(Foam::IOobject("epsilonS",time.timeName(),*candidate.gasMesh,
        Foam::IOobject::READ_IF_PRESENT,Foam::IOobject::NO_WRITE),*candidate.gasMesh,
        Foam::dimensionedScalar("epsilonS",Foam::dimless,0));
    importGasFields(*candidate.gasMesh,candidate.model,state);
    const auto* prescribed=solidProperties.subDictPtr("boundaries");
    for(const auto& patch:candidate.gasMesh->boundaryMesh()){
        if(prescribed&&prescribed->found(patch.name()))continue;
        for(int i=0;i<patch.size();++i){
            const int face=patch.start()+i;
            auto& kind=state.gasMesh.boundaryKind[face];
            const auto& bc=state.gasMesh.gasBoundary->faces[face];
            if(kind!=BoundaryKind::Slip||bc.geometry!=int(ugkp::boundary::Geometry::Standard))continue;
            const bool suppliesState=bc.rhoMode||bc.tMode||bc.pMode==int(ugkp::boundary::Scalar::Total)
                ||bc.uMode==int(ugkp::boundary::Velocity::Fixed)||bc.uMode==int(ugkp::boundary::Velocity::CharacteristicTotal)
                ||bc.solidMode==1;
            kind=suppliesState?BoundaryKind::Inlet:BoundaryKind::Outlet;
        }
    }
    importSolidFields(*candidate.solidMesh,candidate.model,state);
    state.surface=importSurface(*candidate.solidMesh,state.solidMesh,surface,solidPatchIds);
    initializeDryInterfaceAux(state);
    attachCoupledSurface(*candidate.gasMesh,interfaces.fluidPatchIds,solidPatchIds,state);
    bindWallSurfaces(candidate.model,state);
    if(candidate.model.physics.enableParticles){
        auto& config=candidate.model.particleInlet;
        const auto& boundary=*state.gasMesh.gasBoundary;
        for(std::size_t face=0;face<boundary.faces.size();++face)
            if(boundary.faces[face].geometry==0&&boundary.faces[face].solidMode>=0
                &&face>=std::size_t(candidate.gasMesh->nInternalFaces()))
                config.faces.push_back(int(face));
        config.temperature=readNumber(particlePhysics,"gpuResidentInjectionTp",candidate.model.particlePhase.minimumTemperature);
        config.theta=readNumber(particlePhysics,"gpuResidentInjectionTheta",0);
        const auto velocity=Foam::readParticleInjectionVelocity(particlePhysics);
        config.velocitySpecified=velocity.specified;
        config.velocity[0]=velocity.value.x();config.velocity[1]=velocity.value.y();config.velocity[2]=velocity.value.z();
        state.particleSourceFaces=config.faces;state.particleSourceResidualMass.assign(config.faces.size(),0);
    }
    importParticles(particlePhysics,candidate.model,state);
    if(candidate.model.physics.enableParticles)
        initializeParticleSampling(state,particlePlan.dynamics.dispersion);
    std::string error;
    require(validateCoupledInput(candidate.model,state,error),error);
    require(validateRuntimeState(candidate.model,state,error),error);
    const Real dt=time.controlDict().lookup<Foam::scalar>("deltaT");
    candidate.state.nextDt=dt;
    Foam::IOdictionary radiationProperties(Foam::IOobject("radiationProperties",time.constant(),time,
        Foam::IOobject::READ_IF_PRESENT,Foam::IOobject::NO_WRITE,false));
    candidate.coupling=readCouplingControls(time,dt,radiationProperties.lookupOrDefault<bool>("enabled",false));
    if(!state.solid.empty())fitMaterialBlocks(work);
    if(candidate.model.physics.meshMotion.elastic)fitMechanicalBlocks(work);
    if(candidate.coupling.clock.radiationPeriod>0){
        if(!plan.pureGasOnly)ugkp::gpu::fitAnchorBlocks(work);
        ugkp::gpu::fitRadiationBlocks(work);
    }
    candidate.material=readMaterialSolverControls(time,solidRegion);
    candidate.coupling.gasMaxDt=candidate.model.physics.maxDt;
    candidate.coupling.materialMaxSubstep=candidate.material.maxSubstep;
    out=std::move(candidate);
}
}}
#endif

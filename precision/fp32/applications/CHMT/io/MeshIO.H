#include "../../../common/thermal/ParticleInitialization.H"
#ifndef CHMT_IO_MESHIO_H
#define CHMT_IO_MESHIO_H
#include "configuration/InputValues.H"
#include "GpuParticleRestartConversion.H"
#include "gasBoundary/FoamInput.H"
#include "mesh/Geometry.H"
#include "DiagnosticsFoam.H"
#include "DiagnosticsCatalogue.H"
#include "core/ThermalBoundary.H"
#include "materials/MaterialCaloric.H"
#include "io/CoupledSurface.H"
namespace chmt {
    namespace io {
        inline void initializeDryInterfaceAux(HostState& state) {
            const auto& surface = state.surface;
            require(surface.area.size() == surface.normal.size()
                && surface.area.size() == surface.baseVelocity.size(), "incomplete dry interface geometry");
            state.surfaceFront.resize(surface.area.size());
            for (std::size_t face = 0; face<surface.area.size(); ++face) {
                auto& auxiliary = state.surfaceFront[face];
                auxiliary.area = surface.area[face];
                auxiliary.normal = toPhysical(surface.normal[face]);
                auxiliary.baseVelocity = surface.baseVelocity[face];
            }
        }
        inline Foam::volScalarField scalarField(const Foam::fvMesh& mesh, const Foam::word& name,
            const Foam::dimensionSet& dimensions) {
            Foam::volScalarField f(Foam::IOobject(name, mesh.time().timeName(), mesh, Foam::IOobject::MUST_READ,
                Foam::IOobject::NO_WRITE), mesh);
            require(f.dimensions() == dimensions, "field dimensions mismatch for "+std::string(name));
            return f;
        }
        inline void importGasFields(const Foam::fvMesh& mesh, const ModelConfig& model, HostState& state) {
            auto rho = scalarField(mesh, "rho", Foam::dimDensity);
            auto T = scalarField(mesh, "T", Foam::dimTemperature);
            Foam::volVectorField U(Foam::IOobject("U", mesh.time().timeName(), mesh, Foam::IOobject::MUST_READ,
                Foam::IOobject::NO_WRITE), mesh);
            require(U.dimensions() == Foam::dimVelocity, "U dimensions mismatch");
            Foam::PtrList<Foam::volScalarField> Y(Ns);
            const bool single=model.physics.gasMode==ugkwp::GasMode::SingleLegacy;
            for (int s = 0; !single&&s<Ns; ++s)Y.set(s, new Foam::volScalarField(scalarField(mesh,
                "Y_"+model.speciesNames[s], Foam::dimless)));
            state.gasMesh.thermalBoundary.assign(mesh.nFaces(),ThermalBoundaryKind::ZeroGradient);
            for(int patch=0;patch<mesh.boundaryMesh().size();++patch) {
                for(int f=0;f<mesh.boundaryMesh()[patch].size();++f) {
                    const int face=mesh.boundaryMesh()[patch].start()+f;
                    state.gasMesh.thermalBoundary[face]=importedThermalBoundary(
                        (T.boundaryField()[patch].type()=="totalTemperature"||T.boundaryField()[patch].type()=="uniformFixedValue")?Foam::word("fixedValue"):T.boundaryField()[patch].type(),state.gasMesh.boundaryKind[face],true);
                }
            }


            ugkp::boundary::foam::initialiseStaticPatches(rho);ugkp::boundary::foam::initialiseStaticPatches(T);ugkp::boundary::foam::initialiseStaticPatches(U);
            for(int species=0;!single&&species<Ns;++species)Y[species].correctBoundaryConditions();
            state.gas.resize(mesh.nCells());
            auto primitive = [&](int cell, int patch, int face) {
                GasPrimitive w;
                if (patch<0) {
                    w.rho = rho[cell];
                    w.temperature = T[cell];
                    w.velocity = toPhysical(point(U[cell]));
                    for (int s = 0; s<Ns; ++s)w.Y[s] = single?(s==model.physics.singleGasSpecies?1:0):Y[s][cell];
                } else {
                    w.rho = rho.boundaryField()[patch][face];
                    w.temperature = T.boundaryField()[patch][face];
                    w.velocity = toPhysical(point(U.boundaryField()[patch][face]));
                    for (int s = 0; s<Ns; ++s)w.Y[s] = single?(s==model.physics.singleGasSpecies?1:0):Y[s].boundaryField()[patch][face];
                }
                GasPrimitive recovered;
                auto q = conservativeGas(w, 1, model.physics);
                require(recoverGas(q, 1, model.physics, recovered),
                    "imported gas caloric expression unavailable");
                return recovered;
            };
            for (int c = 0; c<mesh.nCells(); ++c){
                const auto w=primitive(c,-1,-1);
                auto q=conservativeGas(w,state.gasMesh.volumes[c],model.physics);
                require(finite(q.mass)&&finite(q.energy),
                    "imported gas caloric expression unavailable");
                state.gas[c]=q;
            }
            for (int patch = 0; patch<mesh.boundaryMesh().size(); ++patch)for (int f = 0; f<mesh.boundaryMesh()[patch].size(); ++f) {
                const int face=mesh.boundaryMesh()[patch].start()+f;


                state.gasMesh.boundaryPrimitive[face]=state.gasMesh.boundaryKind[face]==BoundaryKind::Empty
                    ?primitive(state.gasMesh.owner[face],-1,-1):primitive(-1,patch,f);
            }
            Foam::volScalarField p(Foam::IOobject("p",mesh.time().timeName(),mesh,
                Foam::IOobject::READ_IF_PRESENT,Foam::IOobject::NO_WRITE),mesh,
                Foam::dimensionedScalar("p",Foam::dimPressure,0));
            if(!p.headerOk()) {
                forAll(p,cell)p[cell]=primitive(cell,-1,-1).pressure;
                forAll(p.boundaryField(),patch)forAll(p.boundaryField()[patch],face)
                    p.boundaryFieldRef()[patch][face]=state.gasMesh.boundaryPrimitive[mesh.boundaryMesh()[patch].start()+face].pressure;
            }
            auto boundary=ugkp::boundary::foam::read(mesh,rho,U,p,T,true);
            if(!single)ugkp::boundary::foam::readComposition(mesh,Y,boundary);


            for(std::size_t f=0;f<boundary.faces.size();++f)if(boundary.faces[f].wave)
                state.gasMesh.boundaryPrimitive[f].pressure=boundary.faces[f].value[ugkp::boundary::Pressure];
            state.gasMesh.gasBoundary=std::make_shared<const ugkp::boundary::Definition>(std::move(boundary));
            if (model.physics.enableSst) {
                auto k = scalarField(mesh, "k", Foam::sqr(Foam::dimVelocity));
                auto omega = scalarField(mesh, "omega", Foam::dimless/Foam::dimTime);
                k.correctBoundaryConditions();omega.correctBoundaryConditions();
                state.sst.resize(mesh.nCells());
                for (int c = 0; c<mesh.nCells(); ++c)state.sst[c] = {state.gas[c].mass*PhysicalReal(k[c]),
                    state.gas[c].mass*PhysicalReal(omega[c])};
                for (int p = 0; p<mesh.boundaryMesh().size(); ++p)for (int f = 0; f<mesh.boundaryMesh()[p].size(); ++f) {
                    const int face=mesh.boundaryMesh()[p].start()+f;
                    auto& w = state.gasMesh.boundarySst[face];
                    if(state.gasMesh.boundaryKind[face]==BoundaryKind::Empty) {
                        const int owner=state.gasMesh.owner[face];w.k=k[owner];w.omega=omega[owner];
                    } else {
                        w.k = k.boundaryField()[p][f];
                        w.omega = omega.boundaryField()[p][f];
                    }
                }
            }
        }
        inline void importParticles(const Foam::dictionary& d, const ModelConfig& model, HostState& state) {
            if (!model.physics.enableParticles) {
                require(!d.found("particles"), "particle input supplied while particles are disabled");
                return;
            }
            require(model.physics.enableGas && !state.gas.empty(), "thermal particles require imported gas");
            const auto& policy = d;
            require(text(policy,"volumeMode","Coupled")=="Coupled",
                "CHMT uses the shared coupled gas/particle phase-volume convention");
            std::vector<PhysicalReal> fractions(state.gas.size(),1);
            std::vector<ParticleQ> particles;
            if (d.found("particles")) {
                const auto& dictionary = d.subDict("particles");
                for (const auto& key:dictionary.toc()) {
                    const auto& value = dictionary.subDict(key);
                    ParticleQ p;
                    p.id = std::stoull(text(value, "id"));
                    p.cell = value.lookup<Foam::label>("cell");
                    p.face = value.lookupOrDefault<Foam::label>("face", -1);
                    p.state = value.lookupOrDefault<Foam::label>("state", 0);
                    p.position = readVector(value, "position");
                    p.velocity = readPhysicalVector(value, "velocity");
                    p.mass = readPhysical(value, "mass");
                    p.energy=value.found("temperature")
                        ?p.mass*ugkwp::ParticleCaloric{}.enthalpy(readPhysical(value,"temperature"))
                        :readPhysical(value,"thermalEnergy");
                    p.diameter = readPhysical(value, "diameter");
                    p.contactAge = readNumber(value, "contactAge", 0);
                    p.contactDuration = readNumber(value, "contactDuration", 0);
                    p.contactArea = readPhysical(value, "contactArea", 0);
                    p.contactRelativeVelocity = readPhysicalVector(value, "contactRelativeVelocity");
                    p.contactMechanicalEnergy = readPhysical(value, "contactMechanicalEnergy", 0);
                    p.rng = std::stoull(text(value, "rng", "1"));
                    if(value.found("thermalHistory")){
                        const auto& d=value.subDict("thermalHistory");auto& h=p.thermal;
                        h.status=d.lookupOrDefault<Foam::label>("status",1);
                        const double originalTemperature=readNumber(d,"temperature");
                        const double legacyCarry=readNumber(d,"specificEnthalpyResidual",0);
                        h.temperature=PhysicalReal(originalTemperature);h.theta=readPhysical(d,"theta",0);
                        array(d,"savedVelocity",h.savedVelocity);
                        h.contactMaximumArea=readPhysical(d,"contactMaximumArea");
                        h.contactPeakFraction=readPhysical(d,"contactPeakFraction");
                        h.coldEnthalpyDatum=readPhysical(d,"coldEnthalpyDatum",0);
                        h.coldProfileRemainder=readPhysical(d,"coldProfileRemainder",0);
                        h.coldFrozenArea=readPhysical(d,"coldFrozenArea",0);h.coldContactAge=readNumber(d,"coldContactAge",0);
                        if(p.state&&model.particleContact.model==3){
                            const auto nodes=scalars(d,"coldNodeSpecificEnthalpy");
                            require(nodes.size()==8,"coldWall1D history requires 8 node enthalpies");
                            for(int j=0;j<8;++j)h.coldNodeSpecificEnthalpy[j]=float(nodes[j]);
                            array(d,"coldRingSolidMass",h.coldRingSolidMass);
                            ugkwp::ParticleCaloric contactLaw;
                            contactLaw.meltingTemperature=model.particleContact.meltingTemperature;
                            contactLaw.mushyRange=model.particleContact.mushyRange;
                            contactLaw.latentHeat=model.particleContact.latentHeat;
                            contactLaw.solidCp=model.particleContact.solidSpecificHeat;
                            if(policy.found("contactCoeffs")){
                                const auto& lawInput=policy.subDict("contactCoeffs");
                                contactLaw.meltingTemperature=readNumber(lawInput,"meltingTemperature",contactLaw.meltingTemperature);
                                contactLaw.mushyRange=readNumber(lawInput,"mushyRange",contactLaw.mushyRange);
                                contactLaw.latentHeat=readNumber(lawInput,"latentHeat",contactLaw.latentHeat);
                                contactLaw.solidCp=readNumber(lawInput,"solidSpecificHeat",contactLaw.solidCp);
                            }
                            ugkwp::particleRestart::importParticleThermalHistory(p,originalTemperature,legacyCarry,&contactLaw);
                        }else{
                            ugkwp::particleRestart::importParticleThermalHistory(p,originalTemperature,legacyCarry);
                        }
                        p.energy=ugkp::thermal::particleSnapshotThermalEnergy(p,model.particleContact.model);
                        h.initialized=true;
                    }
                    require(ugkp::thermal::initializeMobileParticleHistory(p,model.particlePhase),
                        "particle needs valid free-particle thermal energy or complete attached thermalHistory");
                    require(p.cell>=0&&std::size_t(p.cell)<fractions.size(),"particle cell is outside the gas mesh");
                    ugkp::thermal::normalizeParticleContactMechanicalEnergy(p);
                    particles.push_back(p);
                }
            }
            if(policy.found("voidFractionValues")){
                fractions=scalars<PhysicalReal>(policy,"voidFractionValues");
                require(fractions.size()==state.gas.size(),"particle void-fraction count must match imported gas cells");
            }else{
                std::vector<PhysicalReal> mass(fractions.size(),0);
                for(const auto& p:particles)if(p.thermal.status)mass[p.cell]+=p.mass;
                for(std::size_t c=0;c<mass.size();++c)
                    fractions[c]=1-mass[c]/(model.particlePhase.rhoSolid*PhysicalReal(state.gasMesh.volumes[c]));
            }
            for(std::size_t c=0;c<fractions.size();++c){
                require(finite(fractions[c])&&fractions[c]>0&&fractions[c]<=1,"invalid gas phase volume fraction");
                state.gas[c]=state.gas[c]*fractions[c];
                if(!state.sst.empty()){state.sst[c].rhoK*=fractions[c];state.sst[c].rhoOmega*=fractions[c];}
            }
            state.gasVoidFraction.swap(fractions);
            state.particles.swap(particles);
        }
        inline void importSolidFields(const Foam::fvMesh& mesh, const ModelConfig& model, HostState& state) {
            const int n = mesh.nCells();
            state.solid.resize(n);
            auto energy = scalarField(mesh, "solidEnergyDensity", Foam::dimEnergy/Foam::dimVolume);
            auto porosity = scalarField(mesh, "porosity", Foam::dimless);


            for(int patch=0;patch<mesh.boundaryMesh().size();++patch) {
                const std::string type=energy.boundaryField()[patch].type();
                require(type=="zeroGradient" || type=="calculated" || type=="cyclic" || type=="empty" || type=="wedge",
                    "solidEnergyDensity boundary operator "+type+" is unsupported; prescribe fixed temperature with solidTemperature [K]");
            }
            for (int c = 0; c<n; ++c) {
                state.solid[c].energy = PhysicalReal(energy[c])*PhysicalReal(state.solidMesh.volumes[c]);
                state.solid[c].porosity = porosity[c];
            }
            for (int j = 0; j<Nc; ++j) {
                auto rho = scalarField(mesh, "rho_"+model.condensedNames[j], Foam::dimDensity);
                for (int c = 0; c<n; ++c)state.solid[c].condensed[j] = PhysicalReal(rho[c])*PhysicalReal(state.solidMesh.volumes[c]);
            }
            for (int j = 0; j<Ns; ++j) {
                auto rho = scalarField(mesh, "rhoPore_"+model.speciesNames[j], Foam::dimDensity);
                for (int c = 0; c<n; ++c)state.solid[c].pore[j] = PhysicalReal(rho[c])*PhysicalReal(state.solidMesh.volumes[c]);
            }
            for (int r = 0; r<model.physics.nReactions; ++r) {
                auto extent = scalarField(mesh, "reactionExtentDensity_"+std::to_string(r),
                    Foam::dimMoles/Foam::dimVolume);
                for (int c = 0; c<n; ++c)state.solid[c].progress[r] = PhysicalReal(extent[c])*PhysicalReal(state.solidMesh.volumes[c]);
            }
            for (const auto& q:state.solid) {
                PhysicalReal T;
                require(recoverSolid(q, model.physics, T),
                    "imported solid caloric expression unavailable");
            }
            state.solidMesh.thermalBoundary.assign(mesh.nFaces(),ThermalBoundaryKind::ZeroGradient);
            Foam::IOobject thermalHeader("solidTemperature",mesh.time().timeName(),mesh,
                Foam::IOobject::READ_IF_PRESENT,Foam::IOobject::NO_WRITE);
            if(Foam::isFile(thermalHeader.objectPath(false)) || Foam::isFile(thermalHeader.objectPath(false)+".gz")) {
                auto thermal=scalarField(mesh,"solidTemperature",Foam::dimTemperature);
                for(int patch=0;patch<mesh.boundaryMesh().size();++patch)for(int f=0;f<mesh.boundaryMesh()[patch].size();++f) {
                    const int face=mesh.boundaryMesh()[patch].start()+f,owner=state.solidMesh.owner[face];
                    const auto policy=importedThermalBoundary(thermal.boundaryField()[patch].type(),state.solidMesh.boundaryKind[face],false);
                    state.solidMesh.thermalBoundary[face]=policy;
                    PhysicalReal T=0;require(recoverSolid(state.solid[owner],model.physics,T),"solid thermal owner caloric expression unavailable");
                    if(policy==ThermalBoundaryKind::FixedValue) {
                        T=thermal.boundaryField()[patch][f];
                    }
                    state.solidMesh.boundaryPrimitive[face].temperature=T;
                }
            }
        }
    }
}
#endif

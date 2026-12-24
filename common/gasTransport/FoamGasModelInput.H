#ifndef UGKWP_SHARED_GAS_MODEL_INPUT_H
#define UGKWP_SHARED_GAS_MODEL_INPUT_H

#include "fvCFD.H"
#include "../DiagnosticsHost.H"
#include "../FoamGasSolverControls.H"
#include "../gasBoundary/FoamInput.H"
#include "GpuBackendApi.H"
#include "gasTransport/GasBuildConfig.H"
#include "gasTransport/GasCapabilities.H"
#include "gasTransport/GasMechanismIO.H"
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace Foam
{

class SharedGasModelInput
{
    using GasReal=ugkwp::GasTableReal;
    static constexpr int N=ugkwp::compiledGasSpecies;
    using Thermo=ugkwp::SpeciesThermoView<GasReal,N>;
    ugkwp::GasModelConfiguration model_;
    ugkwp::GasMechanismConfiguration mechanism_;
    std::string modelText_;
    std::string mechanismText_;
    PtrList<volScalarField> massFractions_;
    PtrList<volScalarField> speciesDensity_;
    autoPtr<IOdictionary> restartIdentity_;
    const fvMesh& mesh_;
    bool restart_=false;

    static void ensureRestartPrecision()
    {

        IOstream::defaultPrecision(max(IOstream::defaultPrecision(),
            static_cast<unsigned>(std::numeric_limits<scalar>::max_digits10)));
    }
    static void checkResult(int result,const char* operation)
    {
        if(result) FatalErrorInFunction<<operation<<": "<<ugkwpGpuResidentStrictLastError()<<exit(FatalError);
    }
    ugkwpGpu::GasSpeciesIdentityV1 identity() const
    {
        return {1,static_cast<std::uint32_t>(ugkwp::compiledGasSpecies),model_.speciesOrderHash,
                model_.thermoHash,mechanism_.mechanismHash};
    }
    static void validateFractions(const GasReal (&y)[N],label patch,label index)
    {
        GasReal sum=0;
        for(int k=0;k<N;++k) {
            if (!std::isfinite(y[k]) || y[k]<0 || y[k]>GasReal(1))
                FatalErrorInFunction<<"Invalid initial mass fraction Y["<<k<<"]="<<y[k]
                    <<" at patch "<<patch<<", index "<<index<<exit(FatalError);
            sum+=y[k];
        }
        if (std::abs(sum-GasReal(1))>GasReal(16*N)*std::numeric_limits<GasReal>::epsilon())
            FatalErrorInFunction<<"Initial mass fractions sum to "<<sum<<" at patch "<<patch
                <<", index "<<index<<". Expected unity."<<exit(FatalError);
    }
    void pointState(const Thermo& thermo,scalar pressure,scalar temperature,const vector& velocity,const GasReal* y,
                    scalar& density,scalar& energy) const
    {
        GasReal rho=std::numeric_limits<GasReal>::quiet_NaN();
        const auto densityStatus=ugkwp::mixtureDensityFromPressureTemperature(
            GasReal(pressure),GasReal(temperature),y,thermo,rho);

        if(densityStatus!=ugkwp::ThermoStatus::Success)
            FatalErrorInFunction<<"Mixture density expression unavailable; status="
                <<static_cast<int>(densityStatus)<<exit(FatalError);
        GasReal internal=std::numeric_limits<GasReal>::quiet_NaN();
        bool evaluated=false;
        const auto energyStatus=ugkwp::evaluateMixtureInternalEnergy(
            y,GasReal(temperature),thermo,internal,&evaluated);
        if(energyStatus!=ugkwp::ThermoStatus::Success || !evaluated)
            FatalErrorInFunction<<"Mixture energy expression unavailable; status="
                <<static_cast<int>(energyStatus)<<exit(FatalError);
        const GasReal ux=static_cast<GasReal>(velocity.x());
        const GasReal uy=static_cast<GasReal>(velocity.y());
        const GasReal uz=static_cast<GasReal>(velocity.z());
        const GasReal total=rho*(internal+GasReal(0.5)*(ux*ux+uy*uy+uz*uz));
        if(!std::isfinite(total))
            FatalErrorInFunction<<"Nonfinite mixture total energy: "<<total<<exit(FatalError);
        density=static_cast<scalar>(rho);energy=static_cast<scalar>(total);
    }
    static vector physicalMomentum(scalar density,const vector& velocity)
    {
        const GasReal rho=static_cast<GasReal>(density);
        return vector(static_cast<scalar>(rho*static_cast<GasReal>(velocity.x())),
                      static_cast<scalar>(rho*static_cast<GasReal>(velocity.y())),
                      static_cast<scalar>(rho*static_cast<GasReal>(velocity.z())));
    }
    static tmp<volScalarField> physicalSpeciesDensity
    (const volScalarField& rho,const volScalarField& fractions)
    {

        tmp<volScalarField> result=volScalarField::New
            ('('+rho.name()+'*'+fractions.name()+')',rho.mesh(),rho.dimensions()*fractions.dimensions());
        auto& values=result.ref().primitiveFieldRef();
        forAll(values,cell)
            values[cell]=static_cast<scalar>(static_cast<GasReal>(rho[cell])
                *static_cast<GasReal>(fractions[cell]));
        auto& boundary=result.ref().boundaryFieldRef();
        forAll(boundary,patch) forAll(boundary[patch],face)
            boundary[patch][face]=static_cast<scalar>(static_cast<GasReal>(rho.boundaryField()[patch][face])
                *static_cast<GasReal>(fractions.boundaryField()[patch][face]));
        return result;
    }
    void initialiseIdentity(const Time& time,const fvMesh& mesh)
    {

        restart_=time.value()!=0
            ||isFile(IOobject("rhoU",time.timeName(),mesh).objectPath(false))
            ||isFile(IOobject("rhoE",time.timeName(),mesh).objectPath(false));
        if(restart_)for(const word& name:wordList{"rho","rhoU","rhoE"})
            if(!isFile(IOobject(name,time.timeName(),mesh).objectPath(false)))
                throw std::runtime_error(ugkp::diagnostics::inputError(
                    {36003,__FILE__,__func__,__LINE__,"gas restart is missing conserved field "+std::string(name)}));
        restartIdentity_.reset(new IOdictionary(IOobject("gasModelIdentity",time.timeName(),mesh,
            restart_?IOobject::READ_IF_PRESENT:IOobject::NO_READ,IOobject::AUTO_WRITE)));
        auto& dict=restartIdentity_();
        // Historical cold starts may have conserved fields but no identity.
        // Never reinterpret a tagged checkpoint using a different species table.
        if (restart_ && !dict.empty()) {
            const auto matches=[&](const char* key,std::uint64_t hash) {
                return dict.lookupOrDefault<string>(key,string())==string(std::to_string(hash));
            };
            if (dict.lookupOrDefault<label>("schemaVersion",0)!=1
                || dict.lookupOrDefault<label>("speciesCount",0)!=N
                || dict.lookupOrDefault<label>("mode",-1)!=label(model_.mode)
                || !matches("speciesOrderHash",model_.speciesOrderHash)
                || !matches("thermoHash",model_.thermoHash)
                || !matches("mechanismHash",mechanism_.mechanismHash))
                throw std::runtime_error("gasModelIdentity mismatch: verify the species order, "
                    "thermo, gas mode and mechanism used to write this checkpoint");
        }
        dict.set("schemaVersion",label(1));
        dict.set("speciesCount",label(ugkwp::compiledGasSpecies));
        dict.set("mode",label(model_.mode));
        dict.set("speciesOrderHash",string(std::to_string(model_.speciesOrderHash)));
        dict.set("thermoHash",string(std::to_string(model_.thermoHash)));
        dict.set("mechanismHash",string(std::to_string(mechanism_.mechanismHash)));
    }
public:
    SharedGasModelInput(const Time& time,const fvMesh& mesh):mesh_(mesh)
    {
        // Prefer a region dictionary. A shared case-level file is also valid
        // for multi-region cases and matches the CHMT gas-model convention.
        const IOobject local("gasModelProperties",time.constant(),mesh,
            IOobject::MUST_READ,IOobject::NO_WRITE,false);
        const IOobject shared("gasModelProperties",time.constant(),time,
            IOobject::MUST_READ,IOobject::NO_WRITE,false);
        const auto& source=isFile(local.objectPath(false))?local:shared;
        if(!isFile(source.objectPath(false))) return;
        try
        {
            IOdictionary dictionary(source);
            ugkp::solverControls::applyGasSolverControlOverrides(dictionary,time,mesh.name());
            OStringStream output;output.precision(std::numeric_limits<double>::max_digits10);
            static_cast<const Foam::dictionary&>(dictionary).write(output,false);
            modelText_=output.str();
            model_=ugkwp::parseGasModelProperties(modelText_);
            ugkp::solverControls::reportGasSolverControls(model_,time,mesh.name());
            if(!active()) return;
            const auto thermo=model_.thermoView<ugkwp::compiledGasSpecies>();
            if(model_.mode==ugkwp::GasMode::MixtureChemistry)
            {
                const std::string mechanismPath=ugkwp::resolveGasMechanismPath(model_,(time.path()/time.constant()).c_str());
                std::ifstream input(mechanismPath);
                if(!input) throw std::runtime_error("cannot read required gas mechanism "+mechanismPath);
                mechanismText_.assign(std::istreambuf_iterator<char>(input),{});
                if(input.bad()) throw std::runtime_error("failed reading gas mechanism "+mechanismPath);
                mechanism_=ugkwp::parseGasMechanismProperties<ugkwp::compiledGasSpecies>(mechanismText_,thermo,model_.phase,model_.speciesNames);
            }
            initialiseIdentity(time,mesh);
        }
        catch(const std::exception& error)
        {FatalErrorInFunction<<error.what()<<exit(FatalError);}
    }
    bool active() const {return model_.mode!=ugkwp::GasMode::SingleLegacy;}
    const ugkwp::GasModelConfiguration& model() const {return model_;}
    void validateNumerics(label flux,label reconstruction,label limiter,label integrator,label turbulence,bool particles,label wallTreatment=0,label boundaryLayerModel=1,bool pairedMixtureParticleCoupling=false) const
    {
        if(!active() && wallTreatment!=2) return;
        ugkwp::GasCapabilityRequest request;
        request.mode=model_.mode;request.fluxScheme=flux;request.reconstruction=reconstruction;
        request.limiter=limiter;request.timeIntegrator=integrator;request.turbulenceModel=turbulence;
        request.sstWallTreatment=wallTreatment;
        request.boundaryLayerModel=boundaryLayerModel;
        request.particleCoupling=particles;
        request.pairedMixtureParticleCoupling=pairedMixtureParticleCoupling;
        request.residentParticleWallCoupling=true;
        const auto result=ugkwp::validateGasCapabilities(request);
        if(!result) FatalErrorInFunction<<"Unsupported shared gas model: "<<result.message<<exit(FatalError);
    }
    void initialiseFields(const Time& time,const fvMesh& mesh,volScalarField& rho,volVectorField& rhoU,
                          volScalarField& rhoE,volVectorField& U,volScalarField& p,volScalarField& temperature)
    {
        if(!active()) return;
        ensureRestartPrecision();
        massFractions_.setSize(ugkwp::compiledGasSpecies);
        forAll(massFractions_,species)
        {
            const word name("Y_"+model_.speciesNames[species]);
            massFractions_.set(species,new volScalarField(IOobject(name,time.timeName(),mesh,
                IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh));
            massFractions_[species].correctBoundaryConditions();
        }
        ugkp::boundary::foam::initialiseStaticPatches(U);ugkp::boundary::foam::initialiseStaticPatches(p);ugkp::boundary::foam::initialiseStaticPatches(temperature);
        const auto thermo=model_.thermoView<N>();
        if(!restart_)forAll(rho,cell)
        {
            GasReal y[ugkwp::compiledGasSpecies];
            forAll(massFractions_,species) y[species]=static_cast<GasReal>(massFractions_[species][cell]);
            validateFractions(y,-1,cell);
            scalar density=0,energy=0;pointState(thermo,p[cell],temperature[cell],U[cell],y,density,energy);
            rho[cell]=density;rhoU[cell]=physicalMomentum(density,U[cell]);rhoE[cell]=energy;
        }
        if(!restart_)forAll(mesh.boundary(),patch)
        {
            forAll(rho.boundaryField()[patch],face)
            {
                GasReal y[ugkwp::compiledGasSpecies];
                forAll(massFractions_,species) y[species]=static_cast<GasReal>(massFractions_[species].boundaryField()[patch][face]);
                scalar density=0,energy=0;
                validateFractions(y,patch,face);
                pointState(thermo,p.boundaryField()[patch][face],temperature.boundaryField()[patch][face],
                    U.boundaryField()[patch][face],y,density,energy);
                rho.boundaryFieldRef()[patch][face]=density;
                rhoU.boundaryFieldRef()[patch][face]=physicalMomentum(density,U.boundaryField()[patch][face]);
                rhoE.boundaryFieldRef()[patch][face]=energy;
            }
        }
        speciesDensity_.setSize(ugkwp::compiledGasSpecies);
        forAll(speciesDensity_,species)
        {
            const word name("rhoY_"+model_.speciesNames[species]);
            if(restart_&&!isFile(IOobject(name,time.timeName(),mesh).objectPath(false)))
                FatalErrorInFunction<<"gas restart is missing "<<name<<exit(FatalError);
            speciesDensity_.set(species,new volScalarField(IOobject(name,time.timeName(),mesh,
                IOobject::READ_IF_PRESENT,IOobject::AUTO_WRITE),physicalSpeciesDensity(rho,massFractions_[species])));

        }
        if(restart_) forAll(rho,cell) {
            GasReal sum=0;
            const GasReal total=GasReal(rho[cell]);
            constexpr GasReal eps=GasReal(64*N)*std::numeric_limits<GasReal>::epsilon();
            forAll(speciesDensity_,k) {
                const GasReal mass=GasReal(speciesDensity_[k][cell]);
                const GasReal y=GasReal(massFractions_[k][cell]);
                if (!(mass>=0 && y>=0 && std::isfinite(y) && std::isfinite(mass))
                    || std::abs(y*total-mass)>eps*total)
                    FatalErrorInFunction<<"Inconsistent restart Y and rhoY for "
                        <<word(model_.speciesNames[k])<<" at cell "<<cell<<exit(FatalError);
                sum+=mass;
            }
            if (!(total>0 && std::isfinite(total) && std::abs(sum-total)<=eps*total))
                FatalErrorInFunction<<"Restart species density sum "<<sum<<" differs from rho "
                    <<total<<" at cell "<<cell<<exit(FatalError);
        }
    }
    void configureResident(void* handle) const
    {
        if(!active()) return;
        const ugkwpGpu::GasModelConfigureArgsV1 config{1,static_cast<std::uint32_t>(model_.mode),
            ugkwp::compiledGasSpecies,0,model_.speciesOrderHash,model_.thermoHash,mechanism_.mechanismHash,
            modelText_.size(),mechanismText_.size()};
        checkResult(ugkwpGpuResidentStrictConfigureGasModelV1(handle,&config,modelText_.data(),mechanismText_.data()),"configure shared gas model");
        Info<<"Shared gas model: api=1 Ns="<<ugkwp::compiledGasSpecies<<" mode="<<label(model_.mode)
            <<" speciesOrderHash="<<word(std::to_string(model_.speciesOrderHash))
            <<" thermoHash="<<word(std::to_string(model_.thermoHash))
            <<" mechanismHash="<<word(std::to_string(mechanism_.mechanismHash))<<nl;
    }
    void uploadInitialSpecies(void* handle) const
    {
        if(!active()) return;
        const auto id=identity();
        std::vector<double> density(std::size_t(mesh_.nCells())*ugkwp::compiledGasSpecies);
        forAll(speciesDensity_,species) forAll(speciesDensity_[species],cell)
            density[std::size_t(species)*mesh_.nCells()+cell]=speciesDensity_[species][cell];
        checkResult(ugkwpGpuResidentStrictUploadSpeciesV1(handle,&id,density.data()),"upload initial shared species density");
        std::vector<double> y(std::size_t(mesh_.nFaces())*ugkwp::compiledGasSpecies);
        std::vector<int> fixed(mesh_.nFaces(),0);
        for(label face=0;face<mesh_.nFaces();++face) forAll(massFractions_,species)
            y[std::size_t(species)*mesh_.nFaces()+face]=massFractions_[species][mesh_.faceOwner()[face]];
        forAll(mesh_.boundary(),patch)
        {
            bool patchFixed=massFractions_[0].boundaryField()[patch].fixesValue();
            forAll(massFractions_,species)
            {
                const auto& field=massFractions_[species].boundaryField()[patch];
                const word type=field.type();
                if(!field.fixesValue() && type!="zeroGradient" && type!="cyclic" && type!="empty"
                   && type!="symmetry" && type!="symmetryPlane" && type!="wedge")
                    FatalErrorInFunction<<"Unsupported mixture composition boundary type "<<type<<exit(FatalError);
                if(field.fixesValue()!=patchFixed)
                    FatalErrorInFunction<<"All species must share the composition boundary operator on patch "<<mesh_.boundary()[patch].name()<<exit(FatalError);
                forAll(field,localFace)
                {
                    const label face=mesh_.boundary()[patch].start()+localFace;
                    fixed[face]=patchFixed?1:0;
                    y[std::size_t(species)*mesh_.nFaces()+face]=field[localFace];
                }
            }
            if (patchFixed && restart_) forAll(mesh_.boundary()[patch],i) {
                GasReal boundary[N];
                for (int k=0;k<N;++k)
                    boundary[k]=GasReal(massFractions_[k].boundaryField()[patch][i]);
                validateFractions(boundary,patch,i);
            }
        }
        checkResult(ugkwpGpuResidentStrictUploadSpeciesBoundaryV1(handle,&id,fixed.data(),y.data()),"upload shared species boundary composition");
    }
    void downloadSpecies(void* handle,const volScalarField& rho)
    {
        if(!active()) return;

        ensureRestartPrecision();
        const auto id=identity();
        std::vector<double> values(std::size_t(mesh_.nCells())*ugkwp::compiledGasSpecies);
        checkResult(ugkwpGpuResidentStrictDownloadSpeciesV1(handle,&id,values.data()),"download accepted shared species");
        forAll(speciesDensity_,species)
        {
            forAll(rho,cell)
            {
                const GasReal value=static_cast<GasReal>(values[std::size_t(species)*mesh_.nCells()+cell]);
                speciesDensity_[species][cell]=static_cast<scalar>(value);
                massFractions_[species][cell]=static_cast<scalar>(value/static_cast<GasReal>(rho[cell]));
            }
            massFractions_[species].correctBoundaryConditions();
            forAll(mesh_.boundary(),patch) forAll(speciesDensity_[species].boundaryField()[patch],face)
                speciesDensity_[species].boundaryFieldRef()[patch][face]=
                    static_cast<scalar>(static_cast<GasReal>(rho.boundaryField()[patch][face])
                        *static_cast<GasReal>(massFractions_[species].boundaryField()[patch][face]));
        }
    }
};
}
#endif

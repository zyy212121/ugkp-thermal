#include "GpuParticleCaloric.H"
#include "../../../common/gpu/ThermalEventGraph.H"
#include "../../../common/gpu/PhysicalEventClock.H"
#include "../../../common/thermal/ThermalEventApi.H"
#include "FoamSolverScheme.H"
#include "FoamThermalDiscretization.H"
#include "../../../common/thermal/radiation/RadiationControls.H"
#include "../../../common/thermal/ThermalCouplingSchedule.H"
#include "../../../common/thermal/SolidEnergyBalance.H"
#include "GpuSolidThermalCoupler.H"
#include "FrozenThermalOutput.H"
#include "../../../common/PrecisionRestart.H"
#include "../../../common/gasBoundary/FoamInput.H"
#include "../../../common/DiagnosticsFoam.H"
#include "../../../common/DiagnosticsCatalogue.H"
#include "../../../common/gpu/FoamSparseSolve.H"
#include "../../../common/gpu/FoamImplicitDiffusion.H"
#include "ThermalHostDiagnostics.H"

#include "fixedGradientFvPatchFields.H"
#include "directFvPatchFieldMapper.H"
#include "entry.H"
#include "ITstream.H"
#include "token.H"
#include "fvmLaplacian.H"
#include "fvmSup.H"
#include "SolverPerformance.H"
#include "zeroGradientFvPatchFields.H"
#include "surfaceFields.H"
#include "OSspecific.H"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <map>

#ifdef UGKWP_USE_CUDA
#include "GpuParticleRadiationCoupler.H"
#include "GpuSolidPatchMapper.H"
#include "GpuThermalExchangeState.H"
#include "MieDoRadiationSolver.H"
#include "MieTable.H"
#include "../gpu/GpuResidentStrict.H"
#include "IOdictionary.H"
#include "OFstream.H"
#include "PtrList.H"
#endif

namespace Foam
{
namespace gpuThermal
{
namespace
{
GpuReal solidVerySmall()
{
    if constexpr (ugkp::precision::compiledBits == 32) return std::numeric_limits<GpuReal>::min();
    else return VSMALL;
}

auto auditEnergy(const ugkp::gpu::ScaledThermalSum& sum)
{
    if constexpr (ugkp::precision::compiledBits == 32) return sum.value;
    else return sum.extended();
}

void solidHostWarning(ugkp::diagnostics::Code code,unsigned site,const fvMesh& mesh,
    const char* description,double observed,double reference,label entity=-1)
{
    using namespace ugkp::diagnostics;
    const auto record=withOperation(makeRecord(code,site,0,0,EntityKind::None,entity,-1,
        observed,reference,0,code==Code::ConservationResidual?Quantity::Conservation:Quantity::Accuracy),
        0,mesh.time().timeIndex(),mesh.time().value());
    reportFoamDiagnostic(record,{site,__FILE__,"solidHostWarning",__LINE__,
        std::string(description)+"; region="+mesh.name().c_str()});
}

[[noreturn]] void solidFailure(const std::string& reason)
{
    throw GpuSolidThermalSolveError(reason);
}

bool finiteScalar(const scalar value)
{
    return std::isfinite(static_cast<double>(value));
}

GpuReal relativeTemperatureChange
(
    const scalarField& previous,
    const scalarField& current
)
{
    GpuReal maximum=0;
    forAll(current,cellI){
        const GpuReal now=GpuReal(current[cellI]),before=GpuReal(previous[cellI]);
        maximum=std::max(maximum,std::abs(now-before)/std::max(std::max(std::abs(now),std::abs(before)),GpuReal(1)));
    }
    return maximum;
}

bool isCoupledPatch(const labelList& coupledPatchIds, const label patchI)
{
    forAll(coupledPatchIds, coupledI)
    {
        if (coupledPatchIds[coupledI] == patchI)
        {
            return true;
        }
    }
    return false;
}

autoPtr<volScalarField> thermalFieldOnMesh
(
    const IOobject& io,
    fvMesh& mesh,
    const volScalarField& source
)
{
    if (&source.mesh() == &mesh)
    {
        return autoPtr<volScalarField>(new volScalarField(io, source));
    }
    if
    (
        source.size() < mesh.nCells()
     || source.boundaryField().size() < mesh.boundary().size()
    )
    {
        solidFailure("solid field is missing required mesh values");
    }
    autoPtr<volScalarField> result
    (
        new volScalarField(io, mesh, source.dimensions())
    );
    forAll(result->primitiveField(), cellI)
    {
        result->primitiveFieldRef()[cellI] = source[cellI];
    }
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        if (source.boundaryField()[patchI].size() < patch.size())
        {
            solidFailure("solid field is missing required boundary values");
        }
        labelList addressing(patch.size());
        forAll(addressing, faceI) addressing[faceI] = faceI;
        const directFvPatchFieldMapper mapper(addressing);
        result->boundaryFieldRef().set
        (
            patchI,
            fvPatchScalarField::New
            (
                source.boundaryField()[patchI], patch,
                result->internalField(), mapper
            ).ptr()
        );
    }
    return result;
}

class ScalarSolverLogSilencer
{
    int previous_;

public:
    ScalarSolverLogSilencer()
    :
        previous_(SolverPerformance<scalar>::debug)
    {
        SolverPerformance<scalar>::debug = 0;
    }

    ~ScalarSolverLogSilencer()
    {
        SolverPerformance<scalar>::debug = previous_;
    }
};

}

scalar clampedAitkenRelaxation
(
    const scalarField& previousResidual,
    const scalarField& currentResidual,
    const scalar previousRelaxation,
    const scalar minimumRelaxation,
    const scalar maximumRelaxation
)
{
    if
    (
        previousResidual.size() < currentResidual.size()
    )
    {
        solidFailure("invalid Aitken relaxation inputs");
    }

    GpuReal numerator = GpuReal(0);
    GpuReal denominator = GpuReal(0);
    forAll(currentResidual, cellI)
    {
        const GpuReal difference =
            GpuReal(currentResidual[cellI]) - GpuReal(previousResidual[cellI]);
        numerator += GpuReal(previousResidual[cellI])*difference;
        denominator += difference*difference;
    }
    if (!finiteScalar(denominator) || denominator <= solidVerySmall())
    {
        return std::min
        (
            std::max(GpuReal(previousRelaxation), GpuReal(minimumRelaxation)),
            GpuReal(maximumRelaxation)
        );
    }

    const GpuReal candidate =
        -GpuReal(previousRelaxation)*numerator/denominator;
    if (!finiteScalar(candidate))
    {
        return std::min
        (
            std::max(GpuReal(previousRelaxation), GpuReal(minimumRelaxation)),
            GpuReal(maximumRelaxation)
        );
    }
    return std::min(std::max(candidate,GpuReal(minimumRelaxation)),GpuReal(maximumRelaxation));
}

scalarField coupledPatchOwnerTemperature
(
    const volScalarField& solidTemperature,
    const label patchI
)
{
    if
    (
        patchI < 0
     || patchI >= solidTemperature.mesh().boundary().size()
    )
    {
        solidFailure("invalid solid coupling patch for owner temperature");
    }
    return scalarField
    (
        solidTemperature.boundaryField()[patchI].patchInternalField()
    );
}

scalarField coupledPatchSurfaceTemperature
(
    const volScalarField& solidTemperature,
    const label patchI
)
{
    if (patchI < 0 || patchI >= solidTemperature.boundaryField().size())
    {
        solidFailure("invalid solid coupling patch for surface temperature");
    }
    const fvPatchScalarField& patch = solidTemperature.boundaryField()[patchI];
    if (!isA<fixedGradientFvPatchScalarField>(patch))
    {
        solidFailure("coupled solid surface must be a fixedGradient patch");
    }


    return scalarField(patch);
}

GpuSolidThermalCandidate::GpuSolidThermalCandidate
(
    autoPtr<volScalarField> temperature,
    const scalar residual,
    const label iterations
)
:
    temperature_(temperature),
    integratedEnergyResidualJ(residual),
    nonlinearIterations(iterations)
{}

const volScalarField& GpuSolidThermalCandidate::temperature() const
{
    return temperature_();
}

namespace {
dictionary startupSolidLinearControls(const fvMesh& mesh,const char* module)
{
    dictionary result;
    const auto& scheme=ugkp::solverControls::startupScheme(mesh.time());
    label maximum=300;
    label minimum=0;
    scalar tolerance=1e-6;
    scalar relative=0;
    scheme.read(module,"maxIter",maximum,"effectiveDefault",mesh.name());
    scheme.read(module,"minIter",minimum,"effectiveDefault",mesh.name());
    scheme.read(module,"tolerance",tolerance,"effectiveDefault",mesh.name());
    scheme.read(module,"relTol",relative,"effectiveDefault",mesh.name());
    result.set("maxIter",maximum);result.set("minIter",minimum);
    result.set("tolerance",tolerance);result.set("relTol",relative);
    return result;
}
}
const dictionary& GpuSolidThermalCandidateSolver::selectedLinearControls() const
{
    return !ugkp::solverControls::thermalDiscretization(mesh_).steady()&&mesh_.data::lookupOrDefault<bool>("finalIteration",false)
        ?finalLinearControls_:normalLinearControls_;
}

GpuSolidThermalCandidateSolver::GpuSolidThermalCandidateSolver
(
    fvMesh& mesh,
    const GpuSolidThermalProperties& properties,
    const labelList& coupledPatchIds,
    const GpuSolidThermalControls& controls,
    const labelList& ownerConductivityPatchIds
)
:
    mesh_(mesh),
    properties_(properties),
    coupledPatchIds_(coupledPatchIds),
    ownerConductivityPatchIds_(ownerConductivityPatchIds),
    controls_(controls)
{


    if constexpr (ugkp::precision::compiledBits == 32) {
        constexpr GpuReal relativeBudget=1e-5f,energyRelativeBudget=1e-4f;
        if(std::isfinite(controls_.nonlinearRelativeTolerance)
            &&controls_.nonlinearRelativeTolerance>=0
            &&controls_.nonlinearRelativeTolerance<relativeBudget)
            controls_.nonlinearRelativeTolerance=relativeBudget;
        if(std::isfinite(controls_.energyRelativeTolerance)
            &&controls_.energyRelativeTolerance>=0
            &&controls_.energyRelativeTolerance<energyRelativeBudget)
            controls_.energyRelativeTolerance=energyRelativeBudget;
    }

    const auto& scheme=ugkp::solverControls::startupScheme(mesh_.time());
    scheme.read("solid.nonlinear","nonlinearMaxIterations",controls_.nonlinearMaxIterations,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","nonlinearRelativeTolerance",controls_.nonlinearRelativeTolerance,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","energyRelativeTolerance",controls_.energyRelativeTolerance,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","energyAbsoluteTolerance",controls_.energyAbsoluteTolerance,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","nonlinearAitken",controls_.nonlinearAitken,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","nonlinearInitialRelaxation",controls_.nonlinearInitialRelaxation,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","nonlinearMinimumRelaxation",controls_.nonlinearMinimumRelaxation,"effectiveDefault",mesh_.name());
    scheme.read("solid.nonlinear","nonlinearMaximumRelaxation",controls_.nonlinearMaximumRelaxation,"effectiveDefault",mesh_.name());
    bool particleContactPicard=false;
    scheme.read("thermalCoupling","particleContactPicard",particleContactPicard,"effectiveDefault",mesh_.name());
    if(particleContactPicard)
        solidFailure("thermalCoupling/particleContactPicard 1 is retired: the particle-solid contact "
            "advances explicitly only; the implicit solve is archived in legacy/contact-picard");
    (void)ugkp::solverControls::thermalDiscretization(mesh_);
    normalLinearControls_=startupSolidLinearControls(mesh_,"solid.linear.normal");
    finalLinearControls_=startupSolidLinearControls(mesh_,"solid.linear.final");
    if constexpr (ugkp::precision::compiledBits == 32) {
        Info<< "FP32 solid engineering stopping budgets: region=" << mesh_.name()
            << " configuredRelative=" << controls.nonlinearRelativeTolerance
            << " effectiveRelative=" << controls_.nonlinearRelativeTolerance
            << " configuredEnergyRelative=" << controls.energyRelativeTolerance
            << " effectiveEnergyRelative=" << controls_.energyRelativeTolerance
            << " energyAbsolute=" << controls_.energyAbsoluteTolerance
            << " (FP32 defaults followed by explicit constant/scheme overrides)"
            << nl;
    }
}

GpuSolidThermalCandidate GpuSolidThermalCandidateSolver::solveTemporarySolidCandidate
(const volScalarField& temperature,const List<scalarField>& energy,scalar interval,
 const ugkp::gpu::ThermalInterfaceEnergyDeviceView& resident,const ugkp::gpu::ThermalInterfaceEnergyDeviceView& appended,const List<scalarField>* gradientEnergy) const
{
    return solveCandidate(temperature,energy,interval,resident,appended,false,nullptr,gradientEnergy);
}
bool GpuSolidThermalCandidateSolver::prepareResident(const volScalarField& temperature,
    const ugkp::gpu::ThermalInterfaceEnergyDeviceView& energy,ugkp::diagnostics::DeviceContext* context,
    const ugkp::gpu::ThermalInterfaceEnergyDeviceView& appended) const
{
    if(!energy.enabled||!energy.interval)return false;
    List<scalarField> initialEnergy(coupledPatchIds_.size());
    forAll(initialEnergy,i)initialEnergy[i].setSize(mesh_.boundary()[coupledPatchIds_[i]].size(),scalar(0));


    solveCandidate(temperature,initialEnergy,1,energy,appended,true,context);
    return bool(residentGraph_);
}
ugkp::gpu::SolidThermalIterationGraph& GpuSolidThermalCandidateSolver::prepareResidentContact(label patch) const
{
    if(!residentGraph_)solidFailure("solid contact resident owner is not prepared");
    const auto& cells=mesh_.boundary()[patch].faceCells();
    residentGraph_->prepareContactWindow(std::vector<int>(cells.begin(),cells.end()));return *residentGraph_;
}
void GpuSolidThermalCandidateSolver::bindParticleContact
(ugkp::gpu::ThermalInterfaceStateDeviceView& view,const std::vector<int>& faces)const{
    auto& port=view.particleContact;
    residentDiffusion_->bindParticleContact(port,faces);
    port.maximumIterations=controls_.nonlinearMaxIterations;
    port.temperatureTolerance=controls_.nonlinearRelativeTolerance;
    port.absoluteEnergyTolerance=controls_.energyAbsoluteTolerance;
    port.relativeEnergyTolerance=controls_.energyRelativeTolerance;
}
ugkp::gpu::ThermalInterfaceStateDeviceView GpuSolidThermalCandidateSolver::prepareParentInterface
(const labelList& contactPairIds,label pairs,bool includeEmissivity)const{
    if(!residentGraph_||!residentDiffusion_||!deviceProperties_||!residentDiffusion_->deviceBoundaryTemperature())
        solidFailure("parent solid interface owner is not prepared");
    labelList offsets(mesh_.boundary().size());label count=0;
    forAll(mesh_.boundary(),p){offsets[p]=count;count+=mesh_.boundary()[p].size();}
    std::vector<int> faces,contact;
    for(label i=0;i<pairs;++i)forAll(mesh_.boundary()[coupledPatchIds_[i]],f){
        faces.push_back(offsets[coupledPatchIds_[i]]+f);contact.push_back(isCoupledPatch(contactPairIds,i)?1:0);
    }
    auto view=deviceProperties_->prepareResidentInterface(faces,contact,includeEmissivity);
    if(!contactPairIds.empty())bindParticleContact(view,faces);
    return view;
}
void GpuSolidThermalCandidateSolver::enqueueParentInterface(void* stream,ugkp::diagnostics::DeviceContext* diagnostics)const{
    if(!residentDiffusion_||!deviceProperties_)solidFailure("parent solid interface owner is not prepared");
    deviceProperties_->enqueueResidentInterface(residentDiffusion_->deviceBoundaryTemperature(),diagnostics,stream,residentDiffusion_->fixedGradientBoundary());
}
void GpuSolidThermalCandidateSolver::advanceResident(void* producerStream) const
{
    if(!residentGraph_)solidFailure("solid resident owner is not prepared");
    residentGraph_->enqueue(producerStream);residentAdvanced_=true;
}
void GpuSolidThermalCandidateSolver::publishResident(volScalarField& temperature) const
{
    if(!residentGraph_||!residentAdvanced_)return;
    const auto report=residentGraph_->collect();


    OStringStream audit;audit.precision(17);
    audit<< "SOLID_BALANCE region=" << mesh_.name() << " time=" << mesh_.time().timeName()
        << " interval=" << report.interval << " iterations=" << report.iteration
        << " valid=" << report.valid << " converged=" << report.converged << " stagnated=" << report.stagnated
        << " enthalpyChange=" << report.convergence.enthalpyChange.binary64()
        << " interfaceEnergy=" << report.convergence.interfaceEnergy.binary64()
        << " externalEnergy=" << report.convergence.externalEnergy.binary64()
        << " residual=" << report.energyResidual.binary64()
        << " limit=" << report.energyLimit.binary64();
    Info<<audit.str()<<nl;
    residentDiffusion_->downloadSolution(temperature.primitiveFieldRef().begin(),temperature.size());
    std::vector<double> boundary,normal;residentDiffusion_->downloadBoundaryState(boundary,normal);
    label offset=0;forAll(temperature.boundaryField(),p){auto& patch=temperature.boundaryFieldRef()[p];
        if(patch.type()=="fixedGradient"){
            auto& gradient=refCast<fixedGradientFvPatchScalarField>(patch).gradient();
            forAll(gradient,f)gradient[f]=normal[offset+f];
        }
        forAll(patch,f)patch[f]=boundary[offset+f];
        offset+=patch.size();
    }
}

GpuSolidThermalCandidate
GpuSolidThermalCandidateSolver::solveCandidate
(
    const volScalarField& registeredTemperature,
    const List<scalarField>& interfaceEnergyJ,
    const scalar deltaTExchange,
    const ugkp::gpu::ThermalInterfaceEnergyDeviceView& residentEnergy,
    const ugkp::gpu::ThermalInterfaceEnergyDeviceView& appendedEnergy,
    const bool prepareOnly,ugkp::diagnostics::DeviceContext* context,const List<scalarField>* gradientEnergy
) const
{
    const auto faceHeat=[&](label patch,label face){
        return gradientEnergy&&patch<gradientEnergy->size()
            ?(*gradientEnergy)[patch][face]:interfaceEnergyJ[patch][face];
    };
    if
    (
        interfaceEnergyJ.size() < coupledPatchIds_.size()
    )
    {
        solidFailure("invalid solid candidate mesh, energy list, or exchange time");
    }

    autoPtr<volScalarField> candidate = thermalFieldOnMesh
    (
        IOobject
        (
            "TsolidCandidate", mesh_.time().timeName(), mesh_,
            IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        mesh_, registeredTemperature
    );

    GpuReal totalInterfaceEnergyJ = GpuReal(0);
    forAll(coupledPatchIds_, coupledI)
    {
        const label patchI = coupledPatchIds_[coupledI];
        if
        (
            patchI < 0
         || patchI >= mesh_.boundary().size()
         || interfaceEnergyJ[coupledI].size() < mesh_.boundary()[patchI].size()
         || !isA<fixedGradientFvPatchScalarField>
            (candidate->boundaryField()[patchI])
        )
        {
            solidFailure("coupled solid patch must be valid fixedGradient with matching energy");
        }
        forAll(mesh_.boundary()[patchI], faceI)
        {
            const scalar energyJ = interfaceEnergyJ[coupledI][faceI];

            totalInterfaceEnergyJ += GpuReal(energyJ);
        }
    }

    const scalarField oldInternal(candidate->primitiveField());
    scalarField previous(candidate->primitiveField());
    bool havePreviousFixedPointResidual = false;
    GpuReal nonlinearRelaxation = controls_.nonlinearInitialRelaxation;
    const dimensionedScalar dt("deltaTExchange", dimTime, deltaTExchange);
    const dimensionSet rhoCpDimensions = dimEnergy/dimVolume/dimTemperature;
    const dimensionSet kappaDimensions = dimPower/dimLength/dimTemperature;
    GpuReal finalResidual = std::numeric_limits<GpuReal>::quiet_NaN();
    GpuReal finalTemperatureResidual =
        std::numeric_limits<GpuReal>::quiet_NaN();
    GpuReal finalSurfaceResidual = std::numeric_limits<GpuReal>::quiet_NaN();
    GpuReal finalSurfaceFluxResidual = std::numeric_limits<GpuReal>::quiet_NaN();
    GpuReal finalEnergyLimit = scalar(0);



    using ugkp::gpu::FixedGradientFace;
    ugkp::gpu::installGpuImplicitDiffusion();
    if (!sparse_) sparse_.reset(new ugkp::gpu::SparseConjugateGradient);
    if (!residentDiffusion_) residentDiffusion_.reset(new ugkp::gpu::ImplicitDiffusion);
    residentDiffusion_->uploadSolution(candidate->primitiveField().begin(),candidate->size());
    labelList residentBoundaryOffset(mesh_.boundary().size());label residentBoundaryCount=0;
    forAll(candidate->boundaryField(),p){residentBoundaryOffset[p]=residentBoundaryCount;residentBoundaryCount+=candidate->boundaryField()[p].size();}
    std::vector<double> residentInterfaceEnergy(residentBoundaryCount,0);std::vector<int> residentInterfaceSelected(residentBoundaryCount,0),residentInterfaceFaces;
    forAll(coupledPatchIds_,i)forAll(interfaceEnergyJ[i],f){const label b=residentBoundaryOffset[coupledPatchIds_[i]]+f;
        residentInterfaceEnergy[b]=interfaceEnergyJ[i][f];residentInterfaceSelected[b]=1;residentInterfaceFaces.push_back(b);}


    residentDiffusion_->setInterfaceEnergy(residentInterfaceFaces,residentEnergy,appendedEnergy);
    bool residentConvergence=false;
    std::vector<int> convergenceSurfaceIndex(residentBoundaryCount,-2);
    std::vector<double> initialBoundaryTemperature;initialBoundaryTemperature.reserve(residentBoundaryCount);
    forAll(candidate->boundaryField(),p)forAll(candidate->boundaryField()[p],f)initialBoundaryTemperature.push_back(candidate->boundaryField()[p][f]);
    int surfaceSlot=0;
    forAll(coupledPatchIds_,i)forAll(mesh_.boundary()[coupledPatchIds_[i]],f){
        const int b=residentBoundaryOffset[coupledPatchIds_[i]]+f;
        convergenceSurfaceIndex[b]=isCoupledPatch(ownerConductivityPatchIds_,coupledPatchIds_[i])?-1:surfaceSlot++;
    }
    mesh_.schemes().setFluxRequired(candidate->name());
    for
    (
        label iteration = 1;
        iteration <= max(label(1), controls_.nonlinearMaxIterations);
        ++iteration
    )
    {
        volScalarField Csec
        (
            IOobject
            (
                "solidCsecCandidate", mesh_.time().timeName(), mesh_,
                IOobject::NO_READ, IOobject::NO_WRITE, false
            ),
            mesh_,
            dimensionedScalar("zero", rhoCpDimensions, scalar(0))
        );
        volScalarField kappa
        (
            IOobject
            (
                "solidKappaCandidate", mesh_.time().timeName(), mesh_,
                IOobject::NO_READ, IOobject::NO_WRITE, false
            ),
            mesh_,
            dimensionedScalar("zero", kappaDimensions, scalar(0))
        );
        if (!deviceProperties_)
        {
            const auto tables = properties_.deviceTables();
            const auto& knots = properties_.caloricKnots();
            deviceProperties_.reset(new ugkp::gpu::SolidThermalProperties
                (tables.data(), knots.begin(), knots.size()));
        }
        if(iteration==1){
            deviceProperties_->setResidentCellAnchors(residentDiffusion_->deviceSolution(),oldInternal.size(),residentDiffusion_->deviceValues().readyStream);
            deviceProperties_->setConvergenceBoundary(convergenceSurfaceIndex,initialBoundaryTemperature);
            residentDiffusion_->prepareFixedGradientBoundary(residentInterfaceSelected,initialBoundaryTemperature);
        }
        std::vector<ugkp::gpu::ThermalPropertyQuery> propertyQueries;
        propertyQueries.reserve(mesh_.nFaces()-mesh_.nInternalFaces());
        std::vector<int> propertySources;propertySources.reserve(residentBoundaryCount);
        forAll(mesh_.boundary(), patchI)
        {
            const bool ownerConductivity = isCoupledPatch(ownerConductivityPatchIds_, patchI);
            const auto& cells = mesh_.boundary()[patchI].faceCells();
            forAll(mesh_.boundary()[patchI], faceI)
            {
                const scalar T = ownerConductivity ? (*candidate)[cells[faceI]]
                    : candidate->boundaryField()[patchI][faceI];
                propertyQueries.push_back({GpuReal(T), GpuReal(T)});
                propertySources.push_back(ownerConductivity?cells[faceI]:-1-residentBoundaryOffset[patchI]-faceI);
            }
        }
        std::vector<ugkp::gpu::ThermalPropertyResult> propertyResults;
        deviceProperties_->evaluateResidentCells(propertyQueries,residentDiffusion_->deviceSolution(),nullptr,mesh_.nCells(),
            ugkp::gpu::ThermalCapacity|ugkp::gpu::ThermalConductivity,true,residentDiffusion_->deviceValues().readyStream,propertyResults,
            iteration>1?residentDiffusion_->deviceBoundaryTemperature():nullptr,&propertySources,!residentConvergence,residentDiffusion_->fixedGradientBoundary());
        const auto checkPropertyResults = [&](const std::vector<ugkp::gpu::ThermalPropertyResult>& results)
        {
        for (std::size_t i=0; i<results.size(); ++i)
        {
            const auto& status = results[i].status;
            if (status.error != ugkp::gpu::ThermalPropertyError::None)
                FatalErrorInFunction << "invalid consumed solid property; region=" << mesh_.name()
                    << "; entry=" << i << "; property=" << status.property
                    << "; temperature=" << status.temperature << "; value=" << status.value
                    << "; kind=" << static_cast<int>(status.error) << exit(FatalError);
            if (status.extrapolated && hostDiagnosticWarningsEnabled())
                WarningInFunction << "finite solid table extrapolation; legacy outOfBounds=error"
                    << "; region=" << mesh_.name() << "; entry=" << i
                    << "; propertyMask=" << status.extrapolated << '\n';
        }
        };
        const auto checkResidentProperties=[&](){
            const auto diagnostic=deviceProperties_->diagnostic();
            if(diagnostic.firstError>=0){const auto& status=diagnostic.error;
                FatalErrorInFunction << "invalid consumed solid property; region=" << mesh_.name()
                    << "; entry=" << diagnostic.firstError << "; property=" << status.property
                    << "; temperature=" << status.temperature << "; value=" << status.value << exit(FatalError);}
            if(diagnostic.firstExtrapolation>=0&&hostDiagnosticWarningsEnabled())WarningInFunction
                << "finite solid table extrapolation; legacy outOfBounds=error; region=" << mesh_.name()
                << "; firstEntry=" << diagnostic.firstExtrapolation << endl;
        };
        if(residentConvergence)checkResidentProperties();else checkPropertyResults(propertyResults);
        std::size_t propertyIndex = 0;
        std::vector<FixedGradientFace> hostWall;
        if(!residentConvergence){
        forAll(candidate->primitiveField(), cellI)
        {
            Csec[cellI] = propertyResults[propertyIndex].capacity;
            kappa[cellI] = propertyResults[propertyIndex++].conductivity;
        }
        forAll(mesh_.boundary(), patchI) forAll(mesh_.boundary()[patchI], faceI)
        {
            Csec.boundaryFieldRef()[patchI][faceI] = propertyResults[propertyIndex].capacity;
            kappa.boundaryFieldRef()[patchI][faceI] = propertyResults[propertyIndex++].conductivity;
        }

        hostWall=residentDiffusion_->downloadFixedGradientBoundary();
        forAll(coupledPatchIds_, coupledI)
        {
            const label patchI = coupledPatchIds_[coupledI];
            fixedGradientFvPatchScalarField& interfacePatch =
                refCast<fixedGradientFvPatchScalarField>
                (
                    candidate->boundaryFieldRef()[patchI]
                );
            forAll(interfacePatch, faceI)
            {
                const GpuReal area = GpuReal(mesh_.magSf().boundaryField()[patchI][faceI]);

                auto& face=hostWall[residentBoundaryOffset[patchI]+faceI];
                face.prescribe(GpuReal(faceHeat(coupledI,faceI)),area,GpuReal(deltaTExchange));
                face.temperatureJump=face.gradient.dividedBy({GpuReal(mesh_.boundary()[patchI].deltaCoeffs()[faceI]),0});
                interfacePatch.gradient()[faceI]=FixedGradientFace::toHost(face.gradient);
            }
        }
        candidate->correctBoundaryConditions();
        }

        const autoPtr<volScalarField> oldTemperature = thermalFieldOnMesh
        (
            IOobject
            (
                "TsolidOldCandidate", mesh_.time().timeName(), mesh_,
                IOobject::NO_READ, IOobject::NO_WRITE, false
            ),
            mesh_, registeredTemperature
        );
        if (!sparse_) sparse_.reset(new ugkp::gpu::SparseConjugateGradient);
        if (!residentDiffusion_) residentDiffusion_.reset(new ugkp::gpu::ImplicitDiffusion);
        const auto deviceFields=deviceProperties_->deviceFields();
        residentDiffusion_->prescribeBoundaryEnergy(residentInterfaceEnergy,residentInterfaceSelected,deltaTExchange,
            deviceFields.conductivity+mesh_.nCells(),deviceFields.readyStream);
        auto equation=ugkp::gpu::residentImplicitThermalEquation
        (
            *residentDiffusion_,*sparse_,kappa,*candidate,Csec,oldTemperature(),deltaTExchange,true,
            deviceFields.capacity,deviceProperties_->deviceCellAnchors(),deviceFields.readyStream,deviceFields.conductivity,true,nullptr,nullptr,deviceFields.conductivity+mesh_.nCells(),!prepareOnly
        );
        residentConvergence=residentDiffusion_->residentIteration();
        if(iteration==1&&residentConvergence){
            const dictionary& linearControls=selectedLinearControls();
            if(equation.configureResidentLocalSolve(linearControls)){
                const int coefficientPlan=deviceProperties_->prepareResidentEvaluation(propertyQueries,propertySources,
                    mesh_.nCells(),ugkp::gpu::ThermalCapacity|ugkp::gpu::ThermalConductivity,true,0);
                std::vector<ugkp::gpu::ThermalPropertyQuery> completionQueries;std::vector<int> completionSources;
                forAll(coupledPatchIds_,i){const label patch=coupledPatchIds_[i];
                    if(isCoupledPatch(ownerConductivityPatchIds_,patch))continue;
                    forAll(candidate->boundaryField()[patch],f){
                        completionQueries.push_back({0,0,ugkp::gpu::ThermalConductivity});
                        completionSources.push_back(-1-residentBoundaryOffset[patch]-f);}}
                const int convergencePlan=deviceProperties_->prepareResidentEvaluation(completionQueries,completionSources,
                    mesh_.nCells(),ugkp::gpu::ThermalEnergy|ugkp::gpu::ThermalTemperatureChange,false,1);
                equation.residentBoundaryFlux();
                ugkp::gpu::SolidThermalResidentProblem problem;problem.cells=mesh_.nCells();problem.surfaceProperties=completionQueries.size();
                problem.coefficientPlan=coefficientPlan;problem.convergencePlan=convergencePlan;problem.interval=deltaTExchange;
                problem.controls={controls_.nonlinearMaxIterations,controls_.nonlinearAitken,GpuReal(controls_.nonlinearRelativeTolerance),
                    GpuReal(controls_.energyAbsoluteTolerance),GpuReal(controls_.energyRelativeTolerance),GpuReal(controls_.nonlinearInitialRelaxation),
                    GpuReal(controls_.nonlinearMinimumRelaxation),GpuReal(controls_.nonlinearMaximumRelaxation),solidVerySmall()};
                if(prepareOnly){
                    ugkp::boundary::Definition schedule;schedule.faces.resize(residentBoundaryCount);
                    std::vector<int> signs(residentBoundaryCount,1);bool scheduled=false;
                    forAll(candidate->boundaryField(),p){const auto& patch=candidate->boundaryField()[p];
                        if(patch.type()!="uniformJump")continue;
                        const auto& cyclic=refCast<const cyclicFvPatchScalarField>(patch);
                        const label owner=cyclic.cyclicPatch().owner()?p:cyclic.cyclicPatch().neighbFvPatch().index();
                        const auto configuration=ugkp::boundary::foam::configuration(candidate->boundaryField()[owner]);
                        ugkp::boundary::foam::function<scalar>(schedule,configuration,"jumpTable",ugkp::boundary::Temperature,
                            schedule.faces,residentBoundaryOffset[p],patch.size());
                        forAll(patch,f)signs[residentBoundaryOffset[p]+f]=cyclic.cyclicPatch().owner()?1:-1;
                        scheduled=true;
                    }
                    if(scheduled)residentDiffusion_->configureBoundaryJumpSchedule(schedule,signs,mesh_.time().value());



                    residentDiffusion_->initializeBoundaryTemperature(initialBoundaryTemperature);
                    problem.deviceInterval=residentEnergy.interval;problem.diagnostics=context;
                    residentGraph_.reset(new ugkp::gpu::SolidThermalIterationGraph(*deviceProperties_,*residentDiffusion_,*sparse_,problem));
                    return GpuSolidThermalCandidate(candidate,0,0);
                }
                ugkp::gpu::SolidThermalIterationGraph graph(*deviceProperties_,*residentDiffusion_,*sparse_,problem);
                graph.enqueue(residentDiffusion_->deviceValues().readyStream);
                ugkp::diagnostics::DeviceContext completed{};
                const auto result=graph.collect(&completed);
                ugkp::diagnostics::dispatch(ugkp::diagnostics::takeSnapshot(completed,ugkp::diagnostics::sourceCatalogue()),ugkp::diagnostics::makeFoamSink());
                if(!result.valid)solidFailure("invalid consumed state in resident solid nonlinear iteration");
                equation.publishSolution();
                return GpuSolidThermalCandidate(candidate,result.energyResidual.binary64(),result.iteration);
            }
        }
        if(prepareOnly)return GpuSolidThermalCandidate(candidate,0,0);
        solverPerformance linearPerformance;
        {
            ScalarSolverLogSilencer silenceSolverLog;
            if (!sparse_) sparse_.reset(new ugkp::gpu::SparseConjugateGradient);
            const dictionary& linearControls = selectedLinearControls();
            linearPerformance = equation.solve(linearControls,!residentConvergence&&!controls_.nonlinearAitken);
        }
        if
        (
            !finiteScalar(linearPerformance.finalResidual())
        )
        {
            std::ostringstream reason;
            reason.precision(17);
            reason
                << "solid linear solve returned a nonfinite residual"
                << "; region=" << mesh_.name()
                << "; nonlinearIteration=" << iteration
                << "; solver=" << linearPerformance.solverName()
                << "; iterations=" << linearPerformance.nIterations()
                << "; initialResidual="
                << linearPerformance.initialResidual()
                << "; finalResidual=" << linearPerformance.finalResidual()
                << "; singular=" << linearPerformance.singular();
            FatalErrorInFunction
                << reason.str().c_str() << "; time=" << mesh_.time().timeName()
                << exit(FatalError);
        }
        if (!linearPerformance.converged())
        {
            const dictionary& linearControls = selectedLinearControls();
            const scalar limit = max(linearControls.lookupOrDefault<scalar>("tolerance",1e-6),
                linearControls.lookupOrDefault<scalar>("relTol",0)*linearPerformance.initialResidual());
            solidHostWarning(ugkp::diagnostics::Code::AccuracyResidual,36020,mesh_,
                "finite solid linear result retained at work limit",linearPerformance.finalResidual(),limit);
        }
        if (controls_.nonlinearAitken)
        {
            nonlinearRelaxation = deviceProperties_->relaxResident
            (
                residentDiffusion_->deviceSolution(),residentDiffusion_->devicePreviousSolution(),previous.size(),
                havePreviousFixedPointResidual, nonlinearRelaxation,
                controls_.nonlinearMinimumRelaxation, controls_.nonlinearMaximumRelaxation, solidVerySmall(),
                residentDiffusion_->deviceValues().readyStream
            );
            if(!residentConvergence)equation.publishSolution();
            havePreviousFixedPointResidual = true;
        }
        if(residentConvergence)residentDiffusion_->refreshBoundaryTemperature();
        else{
            candidate->correctBoundaryConditions();
            if(hostWall.empty())hostWall=residentDiffusion_->downloadFixedGradientBoundary();
            forAll(coupledPatchIds_,i){
                const label p=coupledPatchIds_[i];auto& patch=candidate->boundaryFieldRef()[p];
                const auto& cells=mesh_.boundary()[p].faceCells();
                forAll(patch,f){
                    auto& face=hostWall[residentBoundaryOffset[p]+f];
                    face.publish(face.faceValue(FixedGradientFace::fromHost((*candidate)[cells[f]]),GpuReal(1)));
                    patch[f]=FixedGradientFace::toHost(face.temperature);
                }
            }
            residentDiffusion_->uploadFixedGradientBoundary(hostWall);
        }
        finalSurfaceResidual = scalar(0);
        finalSurfaceFluxResidual = scalar(0);


        propertyQueries.clear();propertySources.clear();
        forAll(coupledPatchIds_, coupledI)
        {
            const label patchI=coupledPatchIds_[coupledI];
            if (isCoupledPatch(ownerConductivityPatchIds_, patchI)) continue;
            forAll(candidate->boundaryField()[patchI], faceI){
                propertyQueries.push_back({GpuReal(candidate->boundaryField()[patchI][faceI]), 0,ugkp::gpu::ThermalConductivity});
                propertySources.push_back(-1-residentBoundaryOffset[patchI]-faceI);
            }
        }
        const std::size_t surfacePropertyCount=propertyQueries.size();
        deviceProperties_->evaluateResidentCells(propertyQueries,residentDiffusion_->deviceSolution(),residentDiffusion_->devicePreviousSolution(),mesh_.nCells(),
            ugkp::gpu::ThermalEnergy|ugkp::gpu::ThermalTemperatureChange,false,residentDiffusion_->deviceValues().readyStream,propertyResults,
            residentDiffusion_->deviceBoundaryTemperature(),&propertySources,!residentConvergence,residentDiffusion_->fixedGradientBoundary());
        if(residentConvergence)checkResidentProperties();else checkPropertyResults(propertyResults);
        if(residentConvergence){
            const auto flux=equation.residentBoundaryFlux();
            const auto metrics=deviceProperties_->convergence(mesh_.nCells(),surfacePropertyCount,
                residentDiffusion_->deviceVolume(),flux,residentDiffusion_->deviceBoundaryTemperature(),
                residentDiffusion_->deviceBoundaryGradient(),residentDiffusion_->deviceBoundaryEnergy(),
                residentDiffusion_->deviceBoundaryArea(),residentDiffusion_->deviceAppliedConductivity(),deltaTExchange,residentDiffusion_->deviceValues().readyStream,residentDiffusion_->fixedGradientBoundary());
            const auto enthalpy=auditEnergy(metrics.enthalpyChange);
            const auto external=auditEnergy(metrics.externalEnergy);
            using AuditReal=decltype(auditEnergy(metrics.enthalpyChange));
            const auto energyResidual=ugkp::thermal::energyBalance::residual(enthalpy,AuditReal(totalInterfaceEnergyJ),external);
            const auto energyScale=std::max(std::max(std::abs(enthalpy),std::abs(AuditReal(totalInterfaceEnergyJ))+std::abs(external)),AuditReal(1));
            const auto limit=AuditReal(controls_.energyAbsoluteTolerance)+AuditReal(controls_.energyRelativeTolerance)*energyScale;
            finalResidual=GpuReal(energyResidual);finalEnergyLimit=GpuReal(limit);
            finalTemperatureResidual=metrics.temperatureChange;finalSurfaceResidual=metrics.surfaceChange;finalSurfaceFluxResidual=metrics.surfaceFluxChange;
            const bool converged=finalTemperatureResidual<=GpuReal(controls_.nonlinearRelativeTolerance)
                &&max(finalSurfaceResidual,finalSurfaceFluxResidual)<=GpuReal(controls_.nonlinearRelativeTolerance)&&std::abs(energyResidual)<=limit;
            if(converged||iteration==max(label(1),controls_.nonlinearMaxIterations)){
                equation.publishSolution();
                if(converged)return GpuSolidThermalCandidate(candidate,finalResidual,iteration);
            }
            continue;
        }
        hostWall=residentDiffusion_->downloadFixedGradientBoundary();
        forAll(coupledPatchIds_,i){
            const label p=coupledPatchIds_[i];
            if(isCoupledPatch(ownerConductivityPatchIds_,p))continue;
            forAll(candidate->boundaryField()[p],f){
                const auto& face=hostWall[residentBoundaryOffset[p]+f];
                const GpuReal q=GpuReal(faceHeat(i,f))/(GpuReal(mesh_.magSf().boundaryField()[p][f])*GpuReal(deltaTExchange));
                finalSurfaceResidual=max(finalSurfaceResidual,face.temperatureChange());
                finalSurfaceFluxResidual=max(finalSurfaceFluxResidual,face.fluxChange(q));
            }
        }
        const auto matrixFlux = equation.boundaryFlux();
        GpuReal externalBoundaryEnergyIntoSolidJ = GpuReal(0);
        forAll(matrixFlux, patchI)
        {
            if (isCoupledPatch(coupledPatchIds_, patchI))
            {
                continue;
            }
            forAll(matrixFlux[patchI], faceI)
            {
                const scalar faceFluxW =
                    matrixFlux[patchI][faceI];

                ugkp::thermal::energyBalance::addOutwardFlux
                (
                    externalBoundaryEnergyIntoSolidJ, GpuReal(deltaTExchange), GpuReal(faceFluxW)
                );
            }
        }

        GpuReal enthalpyChangeJ = GpuReal(0);
        finalTemperatureResidual = scalar(0);
        forAll(candidate->primitiveField(), cellI)
        {
            const auto& value=propertyResults[surfacePropertyCount+cellI];
            ugkp::thermal::energyBalance::addProduct(enthalpyChangeJ,GpuReal(mesh_.V()[cellI]),value.energy);
            finalTemperatureResidual=max(finalTemperatureResidual, value.relativeChange);
        }
        finalResidual = ugkp::thermal::energyBalance::residual
        (
            enthalpyChangeJ, GpuReal(totalInterfaceEnergyJ), externalBoundaryEnergyIntoSolidJ
        );

        const GpuReal energyScale = max
        (
            max
            (
                mag(enthalpyChangeJ),
                mag(totalInterfaceEnergyJ)
              + mag(externalBoundaryEnergyIntoSolidJ)
            ),
            GpuReal(1)
        );
        const bool temperatureConverged =
            finalTemperatureResidual <= GpuReal(controls_.nonlinearRelativeTolerance);
        finalEnergyLimit = GpuReal(controls_.energyAbsoluteTolerance)
          + GpuReal(controls_.energyRelativeTolerance)*energyScale;
        const bool energyConverged = mag(finalResidual) <= finalEnergyLimit;
        const bool surfaceConverged =
            max(finalSurfaceResidual, finalSurfaceFluxResidual)
         <= GpuReal(controls_.nonlinearRelativeTolerance);
        if (temperatureConverged && surfaceConverged && energyConverged)
        {
            return GpuSolidThermalCandidate(candidate, finalResidual, iteration);
        }
        previous = candidate->primitiveField();
    }

    solidHostWarning(ugkp::diagnostics::Code::AccuracyResidual,36021,mesh_,
        "solid nonlinear budget exhausted; computed candidate retained",
        max(finalTemperatureResidual,max(finalSurfaceResidual,finalSurfaceFluxResidual)),
        controls_.nonlinearRelativeTolerance);
    if(mag(finalResidual)>finalEnergyLimit)
        solidHostWarning(ugkp::diagnostics::Code::ConservationResidual,36022,mesh_,
            "finite solid candidate energy balance",finalResidual,finalEnergyLimit);

    return GpuSolidThermalCandidate
    (
        candidate, finalResidual, max(label(1), controls_.nonlinearMaxIterations)
    );
}

ugkp::gpu::ThermalSolidContactDeviceView GpuSolidThermalCandidateSolver::contactState
(const volScalarField& temperature,const label patch,const bool initialise) const
{
    if(!residentDiffusion_)residentDiffusion_.reset(new ugkp::gpu::ImplicitDiffusion);
    if(initialise)residentDiffusion_->uploadSolution(temperature.primitiveField().begin(),temperature.size());
    if(!deviceProperties_){const auto tables=properties_.deviceTables();const auto& knots=properties_.caloricKnots();
        deviceProperties_.reset(new ugkp::gpu::SolidThermalProperties(tables.data(),knots.begin(),knots.size()));}
    const auto& owners=mesh_.boundary()[patch].faceCells();std::vector<int> cells(owners.begin(),owners.end());
    std::vector<ugkp::gpu::ThermalPropertyResult> status;
    const auto view=deviceProperties_->contactState(cells,residentDiffusion_->deviceTemperature(),residentDiffusion_->deviceValues().readyStream,status);
    for(std::size_t i=0;i<status.size();++i){const auto& value=status[i].status;
        if(value.error!=ugkp::gpu::ThermalPropertyError::None)FatalErrorInFunction
            << "invalid consumed solid contact conductivity; region=" << mesh_.name() << "; face=" << i
            << "; temperature=" << value.temperature << "; value=" << value.value << exit(FatalError);
        if(value.extrapolated&&hostDiagnosticWarningsEnabled())WarningInFunction
            << "finite solid contact conductivity extrapolation; region=" << mesh_.name() << "; face=" << i << endl;}
    return view;
}

ugkp::gpu::ThermalInterfaceStateDeviceView GpuSolidThermalCandidateSolver::interfaceState
(
    const labelList& contactPairIds,const label pairs,const bool includeEmissivity,ugkp::diagnostics::DeviceContext* context
) const
{
    if(!residentDiffusion_||!deviceProperties_||!residentDiffusion_->deviceBoundaryTemperature())return {};
    if(residentGraph_&&residentAdvanced_)residentGraph_->awaitCompletion();
    labelList offsets(mesh_.boundary().size());label count=0;
    forAll(mesh_.boundary(),p){offsets[p]=count;count+=mesh_.boundary()[p].size();}
    std::vector<int> faces,contact;
    for(label i=0;i<pairs;++i)forAll(mesh_.boundary()[coupledPatchIds_[i]],f){
        faces.push_back(offsets[coupledPatchIds_[i]]+f);contact.push_back(isCoupledPatch(contactPairIds,i)?1:0);}
    std::vector<ugkp::gpu::ThermalPropertyResult> status;
    auto view=deviceProperties_->interfaceState(faces,contact,residentDiffusion_->deviceBoundaryTemperature(),
        residentDiffusion_->deviceValues().readyStream,status,includeEmissivity,context,nullptr,residentDiffusion_->fixedGradientBoundary());
    if(!contactPairIds.empty())bindParticleContact(view,faces);
    for(std::size_t i=0;i<status.size();++i){const auto& value=status[i].status;
        if(value.error!=ugkp::gpu::ThermalPropertyError::None)FatalErrorInFunction
            << "invalid consumed contact-wall property; region=" << mesh_.name() << "; face=" << i
            << "; property=" << value.property << "; temperature=" << value.temperature
            << "; value=" << value.value << exit(FatalError);
        if(value.extrapolated&&hostDiagnosticWarningsEnabled())WarningInFunction
            << "finite contact-wall property extrapolation; region=" << mesh_.name() << "; face=" << i << endl;
    }
    return view;
}

void GpuSolidThermalCandidateSolver::publishSolidCandidate
(
    const GpuSolidThermalCandidate& candidate,
    volScalarField& registeredTemperature
) const
{
    if
    (
        candidate.temperature().size() < registeredTemperature.size()
     || candidate.temperature().boundaryField().size()
        < registeredTemperature.boundaryField().size()
    )
    {
        solidFailure("solid candidate is missing required publication values");
    }
    registeredTemperature.primitiveFieldRef() =
        candidate.temperature().primitiveField();
    forAll(registeredTemperature.boundaryField(), patchI)
    {
        if (candidate.temperature().boundaryField()[patchI].size()
            < registeredTemperature.boundaryField()[patchI].size())
        {
            solidFailure("solid candidate is missing required boundary publication values");
        }
        registeredTemperature.boundaryFieldRef()[patchI] ==
            candidate.temperature().boundaryField()[patchI];
        if
        (
            isA<fixedGradientFvPatchScalarField>
            (registeredTemperature.boundaryField()[patchI])
         && isA<fixedGradientFvPatchScalarField>
            (candidate.temperature().boundaryField()[patchI])
        )
        {
            refCast<fixedGradientFvPatchScalarField>
            (
                registeredTemperature.boundaryFieldRef()[patchI]
            ).gradient() =
                refCast<const fixedGradientFvPatchScalarField>
                (
                    candidate.temperature().boundaryField()[patchI]
                ).gradient();
        }
    }
    registeredTemperature.correctBoundaryConditions();
}

}
}

#ifdef UGKWP_USE_CUDA

namespace Foam
{
namespace gpuThermal
{
namespace
{
const dictionary& exactSubDictionary
(
    const dictionary& parent,
    const word& name
)
{
    const entry* item = parent.lookupEntryPtr(name, false, false);
    if (item == nullptr || !item->isDict())
    {
        solidFailure("missing required dictionary " + std::string(name.c_str()));
    }
    return item->dict();
}

template<class Value>
Value exactLookup(const dictionary& dict, const word& name)
{
    if (!dict.found(name, false, false))
    {
        solidFailure("missing required entry " + std::string(name.c_str()));
    }
    return dict.lookup<Value>(name, false, false);
}

List<SolidPatchPair> readPatchPairs(const dictionary& coupling)
{
    if (!coupling.found("coupledInterfaces", false, false))
    {
        solidFailure("missing required coupledInterfaces list");
    }
    PtrList<dictionary> pairDictionaries
    (
        coupling.lookup("coupledInterfaces", false, false)
    );
    if (pairDictionaries.empty())
    {
        solidFailure("coupledInterfaces must contain at least one pair");
    }
    List<SolidPatchPair> result(pairDictionaries.size());
    forAll(pairDictionaries, pairI)
    {
        result[pairI].fluidPatch =
            exactLookup<word>(pairDictionaries[pairI], "fluidPatch");
        result[pairI].solidPatch =
            exactLookup<word>(pairDictionaries[pairI], "solidPatch");
    }
    return result;
}

List<SolidPatchPair> readFluidSolidPatchPairs
(
    const dictionary& coupling,
    const word& primarySolidRegion
)
{
    PtrList<dictionary> entries
    (
        coupling.lookup("fluidSolidInterfaces", false, false)
    );
    if (entries.empty())
    {
        solidFailure("fluidSolidInterfaces must contain at least one pair");
    }
    List<SolidPatchPair> result(entries.size());
    forAll(entries, pairI)
    {
        if
        (
            exactLookup<word>(entries[pairI], "solidRegion")
         != primarySolidRegion
         || exactLookup<word>(entries[pairI], "mapping")
         != "conservativeNonConformal"
        )
        {
            solidFailure("fluid-solid interface must target the primary solid with conservativeNonConformal mapping");
        }
        result[pairI].fluidPatch =
            exactLookup<word>(entries[pairI], "fluidPatch");
        result[pairI].solidPatch =
            exactLookup<word>(entries[pairI], "solidPatch");
    }
    return result;
}

SolidPatchPair readSolidSolidPatchPair
(
    const dictionary& coupling,
    const word& firstRegion,
    const word& secondRegion
)
{
    PtrList<dictionary> entries
    (
        coupling.lookup("solidSolidInterfaces", false, false)
    );
    if (entries.size() != 1)
    {
        solidFailure("v2 requires exactly one solid-solid interface");
    }
    const dictionary& entry = entries[0];
    if (exactLookup<word>(entry, "mapping") != "oneToOneConformal")
    {
        solidFailure("solid-solid interface requires the oneToOneConformal operator");
    }
    const word first = exactLookup<word>(entry, "firstRegion");
    const word second = exactLookup<word>(entry, "secondRegion");
    SolidPatchPair result;
    if (first == firstRegion && second == secondRegion)
    {
        result.fluidPatch = exactLookup<word>(entry, "firstPatch");
        result.solidPatch = exactLookup<word>(entry, "secondPatch");
    }
    else if (second == firstRegion && first == secondRegion)
    {
        result.fluidPatch = exactLookup<word>(entry, "secondPatch");
        result.solidPatch = exactLookup<word>(entry, "firstPatch");
    }
    else solidFailure("solid-solid interface is missing its selected region endpoint");
    return result;
}



}

class GpuSolidThermalCouplerData
{
public:
    Time& runTime;
    fvMesh& fluidMesh;
    GpuParticleResidentSolver& resident;
    dictionary resolvedConfiguration;
    ThermalExchangeWriteEventStateMachine writeState;
    ChtRestartSnapshot frozenRestart;
    ugkp::gpu::RadiationWarmStart frozenRadiation;

    std::future<void> outputWorker;
    bool threeRegion;
    word auxiliarySolidRegion;
    autoPtr<fvMesh> auxiliarySolidMesh;
    autoPtr<volScalarField> TauxiliarySolid;
    autoPtr<GpuSolidThermalProperties> auxiliaryProperties;
    autoPtr<GpuSolidThermalCandidateSolver> auxiliaryCandidateSolver;
    autoPtr<OneToOneConformalSolidPatchMapper> solidInterfaceMapper;
    std::unique_ptr<ugkp::gpu::SolidThermalContact> solidContact;
    std::unique_ptr<ugkp::gpu::SolidContactIterationGraph> solidContactGraph;
    word solidRegion;
    autoPtr<fvMesh> solidMesh;
    autoPtr<volScalarField> Tsolid;
    autoPtr<GpuSolidThermalProperties> properties;
    autoPtr<GpuSolidPatchMapper> mapper;
    autoPtr<MieTable> mieTable;
    autoPtr<MieDoRadiationSolver> radiationSolver;
    autoPtr<GpuParticleRadiationCoupler> particleRadiationCoupler;
    scalar lastRadiationIntervalS=0;
    bool seedRadiation=false;
    autoPtr<GpuSolidThermalCandidateSolver> solidCandidateSolver;
    bool radiationEnabled;
    GpuReal rhoSolid;
    GpuReal particleHeatFactor;
    ugkp::gpu::OutputCouplingClock couplingClock;
    label solidInterfaceMaxIterations;
    GpuReal solidInterfaceTemperatureTolerance;
    GpuReal solidInterfaceEnergyTolerance;
    bool wallInitialised;
    labelList particleContactPairIds;
    labelList particleContactFluidPatchIds;
    autoPtr<surfaceScalarField> gasConvectiveWallHeatFlux;
    autoPtr<surfaceScalarField> particleRadiationWallHeatFlux;
    autoPtr<surfaceScalarField> particleStuckWallHeatFlux;
    autoPtr<surfaceScalarField> particleReflectedWallHeatFlux;
    autoPtr<surfaceScalarField> particleLensWallHeatFlux;

    std::shared_ptr<ugkp::gpu::ThermalEventGraph> thermalEvent;
    ugkp::gpu::RadiationMaterialDeviceView parentRadiation;
    ugkp::gpu::ThermalInterfaceStateDeviceView parentWall;

    GpuSolidThermalCouplerData
    (
        Time& runTimeValue,
        fvMesh& fluidMeshValue,
        GpuParticleResidentSolver& residentValue,
        const dictionary& configuration,
        const ThermalExchangeRestartState& restartState
    )
    :
        runTime(runTimeValue),
        fluidMesh(fluidMeshValue),
        resident(residentValue),
        resolvedConfiguration(configuration),
        writeState(restartState),
        threeRegion(false),
        auxiliarySolidRegion(),
        auxiliarySolidMesh(nullptr),
        TauxiliarySolid(nullptr),
        auxiliaryProperties(nullptr),
        auxiliaryCandidateSolver(nullptr),
        solidInterfaceMapper(nullptr),
        solidRegion(),
        solidMesh(nullptr),
        Tsolid(nullptr),
        properties(nullptr),
        mapper(nullptr),
        mieTable(nullptr),
        radiationSolver(nullptr),
        particleRadiationCoupler(nullptr),
        solidCandidateSolver(nullptr),
        radiationEnabled(true),
        rhoSolid(0),
        particleHeatFactor(0),
        solidInterfaceMaxIterations(1),
        solidInterfaceTemperatureTolerance(0),
        solidInterfaceEnergyTolerance(0),
        wallInitialised(false),
        particleContactPairIds(),
        particleContactFluidPatchIds(),
        gasConvectiveWallHeatFlux(nullptr),
        particleRadiationWallHeatFlux(nullptr),
        particleStuckWallHeatFlux(nullptr),
        particleReflectedWallHeatFlux(nullptr),
        particleLensWallHeatFlux(nullptr)
    {
        const dictionary& coupling =
            exactSubDictionary(resolvedConfiguration, "solidThermalCoupling");
        const entry* versionEntry =
            coupling.lookupEntryPtr("formatVersion", false, false);
        label formatVersion = 0;
        if (versionEntry && versionEntry->isStream())
        {
            const ITstream& version = versionEntry->stream();
            if (!version.empty() && version[0].isLabel())
            {
                formatVersion = version[0].labelToken();
            }
        }


        threeRegion = formatVersion == 2
          || (formatVersion != 1
           && coupling.found("solidSolidInterfaces", false, false));
        radiationEnabled=coupling.lookupOrDefault<bool>("radiationEnabled",true);
        couplingClock=ugkp::thermal::readOutputCouplingClock(runTime,radiationEnabled);
        Info<<"CHT_COUPLING_CLOCK outputPeriod="<<couplingClock.outputPeriod
            <<" contactPeriod="<<couplingClock.contactPeriod
            <<" radiationPeriod="<<couplingClock.radiationPeriod
            <<" contactScheduleActive="<<(couplingClock.radiationPeriod<=0 ||
                !ugkp::gpu::reachedEventTime(couplingClock.contactPeriod,couplingClock.radiationPeriod))
            <<Foam::nl;
        if (threeRegion)
        {
            solidRegion = exactLookup<word>(coupling, "primarySolidRegion");
            const auto& interfaceScheme=ugkp::solverControls::startupScheme(runTime);
            interfaceScheme.read("solid.interface","solidInterfaceMaxIterations",solidInterfaceMaxIterations,"effectiveDefault",solidRegion);
            interfaceScheme.read("solid.interface","solidInterfaceTemperatureRelativeTolerance",solidInterfaceTemperatureTolerance,"effectiveDefault",solidRegion);
            interfaceScheme.read("solid.interface","solidInterfaceEnergyRelativeTolerance",solidInterfaceEnergyTolerance,"effectiveDefault",solidRegion);

            PtrList<dictionary> solidInterfaces
            (
                coupling.lookup("solidSolidInterfaces", false, false)
            );
            if (solidInterfaces.size() != 1)
            {
                solidFailure("v2 requires exactly one solid-solid interface");
            }
            const word first = exactLookup<word>(solidInterfaces[0], "firstRegion");
            const word second = exactLookup<word>(solidInterfaces[0], "secondRegion");
            if (second == solidRegion) auxiliarySolidRegion = first;
            else if (first == solidRegion) auxiliarySolidRegion = second;
            else solidFailure("solid-solid interface has no primary solid endpoint");
        }
        else
        {
            if (exactLookup<word>(coupling, "mapping") != "oneToOneConformal")
            {
                solidFailure("v1 requires oneToOneConformal mapping");
            }
            solidRegion = exactLookup<word>(coupling, "solidRegion");
        }
        solidMesh.reset
        (
            new fvMesh
            (
                IOobject
                (
                    solidRegion, runTime.timeName(), runTime,
                    IOobject::MUST_READ, IOobject::AUTO_WRITE, true
                ),
                false
            )
        );
        Tsolid.reset
        (
            new volScalarField
            (
                IOobject
                (
                    "T", runTime.timeName(), solidMesh(),
                    IOobject::MUST_READ, IOobject::AUTO_WRITE, true
                ),
                solidMesh()
            )
        );
        if (threeRegion)
        {
            auxiliarySolidMesh.reset
            (
                new fvMesh
                (
                    IOobject
                    (
                        auxiliarySolidRegion, runTime.timeName(), runTime,
                        IOobject::MUST_READ, IOobject::AUTO_WRITE, true
                    ),
                    false
                )
            );
            TauxiliarySolid.reset
            (
                new volScalarField
                (
                    IOobject
                    (
                        "T", runTime.timeName(), auxiliarySolidMesh(),
                        IOobject::MUST_READ, IOobject::AUTO_WRITE, true
                    ),
                    auxiliarySolidMesh()
                )
            );
            const dictionary& regions =
                exactSubDictionary(coupling, "solidRegions");
            properties.reset
            (
                new GpuSolidThermalProperties
                (
                    exactSubDictionary
                    (
                        exactSubDictionary(regions, solidRegion),
                        "properties"
                    )
                )
            );
            auxiliaryProperties.reset
            (
                new GpuSolidThermalProperties
                (
                    exactSubDictionary
                    (
                        exactSubDictionary(regions, auxiliarySolidRegion),
                        "properties"
                    )
                )
            );
            const List<SolidPatchPair> pairs
            (
                readFluidSolidPatchPairs(coupling, solidRegion)
            );
            mapper.reset
            (
                new ConservativeNearestSolidPatchMapper
                (
                    fluidMesh, solidMesh(), pairs
                )
            );
            List<SolidPatchPair> solidPairs(1);
            solidPairs[0] = readSolidSolidPatchPair
            (
                coupling, auxiliarySolidRegion, solidRegion
            );
            solidInterfaceMapper.reset
            (
                new OneToOneConformalSolidPatchMapper
                (
                    auxiliarySolidMesh(), solidMesh(), solidPairs, true
                )
            );
        }
        else
        {
            properties.reset
            (
                new GpuSolidThermalProperties
                (
                    exactSubDictionary(coupling, "properties")
                )
            );
            const List<SolidPatchPair> pairs(readPatchPairs(coupling));
            mapper.reset
            (
                new OneToOneConformalSolidPatchMapper
                (
                    fluidMesh, solidMesh(), pairs
                )
            );
        }
        forAll(mapper->solidPatchIds(), pairI)
        {
            const label patchI = mapper->solidPatchIds()[pairI];
            if (!isA<fixedGradientFvPatchScalarField>(Tsolid->boundaryField()[patchI]))
            {
                solidFailure("coupled solid T patch must use fixedGradient");
            }
        }
        if (threeRegion)
        {
            const label auxiliaryPatchI =
                solidInterfaceMapper->fluidPatchIds()[0];
            const label primaryPatchI =
                solidInterfaceMapper->solidPatchIds()[0];
            if
            (
                !isA<fixedGradientFvPatchScalarField>
                (TauxiliarySolid->boundaryField()[auxiliaryPatchI])
             || !isA<fixedGradientFvPatchScalarField>
                (Tsolid->boundaryField()[primaryPatchI])
            )
            {
                solidFailure("solid-solid T patches must use fixedGradient");
            }
        }

        const dictionary& particleContract = resolvedConfiguration.found
        (
            "resolvedParticleContract", false, false
        )
          ? exactSubDictionary(resolvedConfiguration, "resolvedParticleContract")
          : exactSubDictionary(coupling, "resolvedParticleContract");
        rhoSolid = exactLookup<scalar>(particleContract, "rhoSolid");
        particleHeatFactor = ugkwp::ParticleCaloric{}.solidCp;
        const scalar TpMin = exactLookup<scalar>(particleContract, "TpMin");
        const scalar TpMax = exactLookup<scalar>(particleContract, "TpMax");
        if (radiationEnabled)
        {
            const dictionary& radiation =
                exactSubDictionary(coupling, "radiation");
            fileName tablePath(exactLookup<fileName>(radiation, "mieTable"));
            if (!tablePath.isAbsolute())
            {
                tablePath = runTime.path()/tablePath;
            }
            mieTable.reset(new MieTable(tablePath));
            const dictionary& doDictionary =
                exactSubDictionary(radiation, "do");
            radiationSolver.reset
            (
                new MieDoRadiationSolver
                (
                    fluidMesh, doDictionary, mieTable(),
                    mapper->fluidPatchIds(), readRadiationControls(doDictionary)
                )
            );
            particleRadiationCoupler.reset
            (
                new GpuParticleRadiationCoupler
                (
                    fluidMesh, mieTable(), radiationSolver(),
                    mapper->fluidPatchIds(), TpMin, TpMax
                )
            );
            particleRadiationCoupler->readWarmStart
            ((runTime.timePath()/"domWarmStart.bin").c_str());
        }
        labelList primaryCoupledPatchIds(mapper->solidPatchIds());
        labelList primaryOwnerConductivityPatchIds;
        if (threeRegion)
        {
            const label oldSize = primaryCoupledPatchIds.size();
            primaryCoupledPatchIds.setSize(oldSize + 1);
            primaryCoupledPatchIds[oldSize] =
                solidInterfaceMapper->solidPatchIds()[0];
            primaryOwnerConductivityPatchIds = solidInterfaceMapper->solidPatchIds();
        }
        solidCandidateSolver.reset
        (
            new GpuSolidThermalCandidateSolver
            (
                solidMesh(), properties(), primaryCoupledPatchIds,
                GpuSolidThermalControls{}, primaryOwnerConductivityPatchIds
            )
        );
        if (threeRegion)
        {
            auxiliaryCandidateSolver.reset
            (
                new GpuSolidThermalCandidateSolver
                (
                    auxiliarySolidMesh(), auxiliaryProperties(),
                    solidInterfaceMapper->fluidPatchIds(),
                    GpuSolidThermalControls{},
                    solidInterfaceMapper->fluidPatchIds()
                )
            );
        }
        resident.configureGasWallEnergyLedger(fluidMesh, mapper->fluidPatchIds());
        labelList interfaceSolidSizes(mapper->size());
        List<labelList> interfaceDestinations(mapper->size());
        scalarField interfaceAreas(resident.configuredGasWallEnergyFaceIds().size());
        label interfaceOffset = 0;
        forAll(interfaceSolidSizes, pairI)
        {
            interfaceSolidSizes[pairI] =
                solidMesh->boundary()[mapper->solidPatchIds()[pairI]].size();
            interfaceDestinations[pairI] = mapper->solidFaceForFluidFace(pairI);
            const scalarField& area =
                fluidMesh.magSf().boundaryField()[mapper->fluidPatchIds()[pairI]];
            forAll(area, faceI) interfaceAreas[interfaceOffset++] = area[faceI];
        }

        gasConvectiveWallHeatFlux.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    "gasConvectiveWallHeatFlux",
                    runTime.timeName(),
                    fluidMesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE,
                    true
                ),
                fluidMesh,
                dimensionedScalar
                (
                    "zero", dimPower/dimArea, scalar(0)
                )
            )
        );
        particleRadiationWallHeatFlux.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    "particleRadiationWallHeatFlux",
                    runTime.timeName(),
                    fluidMesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE,
                    true
                ),
                fluidMesh,
                dimensionedScalar
                (
                    "zero", dimPower/dimArea, scalar(0)
                )
            )
        );
        scalarField initialRadiationPower;
        if(radiationEnabled){
            const bool clean=ugkp::gpu::sameEventTime(restartState.completedSimulationTimeS,
                restartState.completedRadiationSimulationTimeS);
            if(!clean)solidFailure("Restart contains an unsettled radiation window. Use a completed output frame.");
            seedRadiation=restartState.initialState||!isFile(particleRadiationWallHeatFlux->objectPath());
            if(!seedRadiation){
                initialRadiationPower.setSize(interfaceAreas.size());
                label slot=0;
                forAll(mapper->fluidPatchIds(),pairI){
                    const auto& flux=particleRadiationWallHeatFlux->boundaryField()[mapper->fluidPatchIds()[pairI]];
                    forAll(flux,f){
                        const scalar power=flux[f]*interfaceAreas[slot];
                        if(!std::isfinite(power))solidFailure("Non-finite radiation predictor in restart field");
                        initialRadiationPower[slot++]=power;
                    }
                }
            }
        }
        resident.configureInterfaceExchange
        (
            interfaceSolidSizes, interfaceDestinations, interfaceAreas, initialRadiationPower
        );
        particleStuckWallHeatFlux.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    resident.particleStuckWallHeatFluxFieldName(),
                    runTime.timeName(),
                    fluidMesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE,
                    true
                ),
                fluidMesh,
                dimensionedScalar("zero", dimPower/dimArea, scalar(0))
            )
        );
        particleReflectedWallHeatFlux.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    resident.particleReflectedWallHeatFluxFieldName(),
                    runTime.timeName(),
                    fluidMesh,
                    IOobject::READ_IF_PRESENT,
                    IOobject::AUTO_WRITE,
                    true
                ),
                fluidMesh,
                dimensionedScalar("zero", dimPower/dimArea, scalar(0))
            )
        );
        particleLensWallHeatFlux.reset
        (
            new surfaceScalarField
            (
                IOobject
                (
                    resident.particleLensWallHeatFluxFieldName(),
                    runTime.timeName(),
                    fluidMesh,
                    IOobject::NO_READ,
                    IOobject::AUTO_WRITE,
                    true
                ),
                fluidMesh,
                dimensionedScalar("zero", dimPower/dimArea, scalar(0))
            )
        );
        if (resident.particleWallHeatTransferEnabled())
        {
            particleContactPairIds.setSize(mapper->size());
            particleContactFluidPatchIds.setSize(mapper->size());
            label nContactPairs = 0;
            forAll(mapper->fluidPatchIds(), pairI)
            {
                const label fluidPatchI = mapper->fluidPatchIds()[pairI];
                if
                (
                    resident.particleWallContactEnabledOnPatch
                    (
                        fluidMesh, fluidPatchI
                    )
                )
                {
                    particleContactPairIds[nContactPairs] = pairI;
                    particleContactFluidPatchIds[nContactPairs] = fluidPatchI;
                    ++nContactPairs;
                }
            }
            particleContactPairIds.setSize(nContactPairs);
            particleContactFluidPatchIds.setSize(nContactPairs);

            forAll(fluidMesh.boundary(), patchI)
            {
                if
                (
                    resident.particleWallContactEnabledOnPatch(fluidMesh, patchI)
                 && !isCoupledPatch(mapper->fluidPatchIds(), patchI)
                )
                {
                    solidFailure
                    (
                        "Every heat-transferring stuck wall patch must belong "
                        "to a CHT coupled solid interface"
                    );
                }
            }
            if (particleContactPairIds.empty())
            {
                solidFailure
                (
                    "Particle-wall heat transfer is enabled but the "
                    "intersection of CHT coupled patches and stuck wall "
                    "patches is empty"
                );
            }
        }
        restorePendingWallEnergyLedgers(restartState);
    }

    void restorePendingWallEnergyLedgers
    (
        const ThermalExchangeRestartState& restartState
    )
    {
        const fileName pendingPath
        (
            runTime.timePath()
           /ThermalRestartPreflight::pendingWallEnergyObjectName()
        );
        if (!Foam::isFile(pendingPath))
        {



            const bool legacyReset = restartState.formatVersion >= 1
                                  && restartState.formatVersion <= 3;
            if (!restartState.initialState && !legacyReset)
            {
                solidFailure("restart is missing its required pending wall-energy ledger");
            }
            return;
        }
        const PendingWallEnergyLedgerSnapshot pending =
            ThermalRestartPreflight::readPendingWallEnergyLedgers
            (
                runTime.timePath(),
                runTime.value(),
                restartState.completedSimulationTimeS,
                restartState.fluidMeshTopologySha1,
                fluidMesh.nFaces()
            );
        const labelList& configuredFaces =
            resident.configuredGasWallEnergyFaceIds();
        const bool sameOrder = pending.faceIds.size() == configuredFaces.size()
         && (configuredFaces.empty() || std::memcmp
            (pending.faceIds.begin(), configuredFaces.begin(),
             static_cast<std::size_t>(configuredFaces.size())*sizeof(label)) == 0);
        if (sameOrder)
        {
            resident.restorePendingWallEnergyLedgers
            (
                pending.gasConvectiveEnergyJ,
                pending.particleDepositedEnergyJ,
                pending.particleReflectedEnergyJ,
                pending.reboundOutputJ,
                pending.lensOutputJ
            );
            return;
        }
        std::map<label, label> rowForFace;
        forAll(configuredFaces, faceI) rowForFace.emplace(configuredFaces[faceI], -1);
        forAll(pending.faceIds, entryI)
        {
            const auto found = rowForFace.find(pending.faceIds[entryI]);
            if (found == rowForFace.end())
            {
                solidFailure("pending wall-energy entry has no configured destination face");
            }


            found->second = entryI;
        }
        scalarField gas(configuredFaces.size());
        scalarField deposited(configuredFaces.size());
        scalarField reflected(configuredFaces.size());
        scalarField rebound(configuredFaces.size()),lens(configuredFaces.size());
        forAll(configuredFaces, faceI)
        {
            const label row = rowForFace.find(configuredFaces[faceI])->second;
            if (row < 0)
            {
                solidFailure("pending wall-energy ledger is missing a required configured face");
            }
            gas[faceI] = pending.gasConvectiveEnergyJ[row];
            deposited[faceI] = pending.particleDepositedEnergyJ[row];
            reflected[faceI] = pending.particleReflectedEnergyJ[row];
            rebound[faceI] = pending.reboundOutputJ[row];
            lens[faceI] = pending.lensOutputJ[row];
        }
        resident.restorePendingWallEnergyLedgers(gas, deposited, reflected, rebound, lens);
    }

    PendingWallEnergyLedgerSnapshot pendingWallEnergySnapshot
    (
        const ThermalExchangeRestartState& state
    ) const
    {
        PendingWallEnergyLedgerSnapshot pending;
        pending.checkpointSimulationTimeS = runTime.value();
        pending.completedExchangeSimulationTimeS =
            state.completedSimulationTimeS;
        pending.fluidMeshTopologySha1 = state.fluidMeshTopologySha1;
        pending.nMeshFaces = fluidMesh.nFaces();
        pending.faceIds = resident.configuredGasWallEnergyFaceIds();
        resident.peekPendingWallEnergyLedgers
        (
            pending.gasConvectiveEnergyJ,
            pending.particleDepositedEnergyJ,
            pending.particleReflectedEnergyJ,
            pending.reboundOutputJ,
            pending.lensOutputJ
        );
        return pending;
    }

    std::pair<fileName, fileName> writePendingWallEnergyTemporary
    (
        const PendingWallEnergyLedgerSnapshot& pending
    ) const
    {
        const fileName finalPath
        (
            runTime.timePath()
           /ThermalRestartPreflight::pendingWallEnergyObjectName()
        );
        const fileName temporaryPath(finalPath + ".tmp");
        std::ofstream os(temporaryPath.c_str(), std::ios::out | std::ios::trunc);
        if (!os)
        {
            solidFailure("cannot create temporary pending wall-energy ledger");
        }
        if
        (
            pending.gasConvectiveEnergyJ.size() != pending.faceIds.size()
         || pending.particleDepositedEnergyJ.size() != pending.faceIds.size()
         || pending.particleReflectedEnergyJ.size() != pending.faceIds.size()
         || pending.reboundOutputJ.size() != pending.faceIds.size()
         || pending.lensOutputJ.size() != pending.faceIds.size()
        )
        {
            solidFailure("pending wall-energy ledger arrays have inconsistent sizes");
        }
        os.setf(std::ios::scientific);
        os.precision(std::numeric_limits<scalar>::max_digits10);
        os << "FoamFile\n{\nversion 2.0;\nformat ascii;\nclass dictionary;\n"
           << "location \"" << runTime.timeName() << "\";\n"
           << "object gpuPendingWallEnergyLedgers;\n}\n\n"
           << "formatVersion 1;\n"
           << "checkpointSimulationTimeS "
           << pending.checkpointSimulationTimeS << ";\n"
           << "completedExchangeSimulationTimeS "
           << pending.completedExchangeSimulationTimeS << ";\n"
           << "nMeshFaces " << pending.nMeshFaces << ";\n"
           << "nEntries " << pending.faceIds.size() << ";\n\n"
           << "entries\n(\n";
        double gasTotal = scalar(0);
        double depositedTotal = scalar(0);
        double reflectedTotal = scalar(0);
        double reboundTotal=0,lensTotal=0;
        forAll(pending.faceIds, entryI)
        {
            const double gas = pending.gasConvectiveEnergyJ[entryI];
            const double deposited = pending.particleDepositedEnergyJ[entryI];
            const double reflected = pending.particleReflectedEnergyJ[entryI];

            gasTotal += gas;
            depositedTotal += deposited;
            reflectedTotal += reflected;
            reboundTotal+=pending.reboundOutputJ[entryI];
            lensTotal+=pending.lensOutputJ[entryI];
            os << "    (" << pending.faceIds[entryI] << " " << gas << " "
               << deposited << " " << reflected << ")\n";
        }
        os << ");\n\n"
           << "gasConvectiveEnergyJ " << gasTotal << ";\n"
           << "particleDepositedEnergyJ " << depositedTotal << ";\n"
           << "particleReflectedAndLensEnergyJ " << reflectedTotal << ";\n"
           << "particleReflectedEnergyJ " << reboundTotal << ";\n"
           << "particleLensEnergyJ " << lensTotal << ";\n";
        const auto writeOutput=[&](const char* name,const scalarField& output){
            os<<name<<" "<<output.size()<<"(";
            forAll(output,i)os<<" "<<output[i];
            os<<" );\n";
        };
        writeOutput("particleReboundEnergyByFaceJ",pending.reboundOutputJ);
        writeOutput("particleLensEnergyByFaceJ",pending.lensOutputJ);
        os.flush();
        os.close();
        if (!os)
        {
            solidFailure("failed completing temporary pending wall-energy ledger");
        }
        return std::make_pair(temporaryPath, finalPath);
    }

    void mapSolidWallTemperatureToFluid(volScalarField& Tgas,bool publishOnly=false)
    {
        const auto deviceInterface=publishOnly?ugkp::gpu::ThermalInterfaceStateDeviceView{}:
            solidCandidateSolver->interfaceState(particleContactPairIds,mapper->size(),radiationEnabled,resident.deviceDiagnostics());
        if(deviceInterface.enabled){
            resident.updateSolidInterfaceState(deviceInterface);
            if(!fluidMesh.time().writeTime())return;
        }
        List<scalarField> contactWallTemperature(particleContactPairIds.size());
        label nextContactI = 0;
        forAll(mapper->fluidPatchIds(), pairI)
        {
            const label fluidPatchI = mapper->fluidPatchIds()[pairI];
            const label solidPatchI = mapper->solidPatchIds()[pairI];
            if (!Tgas.boundaryField()[fluidPatchI].fixesValue())
            {
                solidFailure("coupled fluid T patch must be fixed-value");
            }
            scalarField solidWallTemperature
            (
                coupledPatchSurfaceTemperature(Tsolid(), solidPatchI)
            );
            const scalarField mapped = mapper->mapSolidScalarToFluid
            (
                pairI, solidWallTemperature
            );
            Tgas.boundaryFieldRef()[fluidPatchI] == mapped;


            if
            (
                nextContactI < particleContactPairIds.size()
             && particleContactPairIds[nextContactI] == pairI
            )
            {
                contactWallTemperature[nextContactI].transfer
                (
                    solidWallTemperature
                );
                ++nextContactI;
            }
        }
        if(publishOnly||deviceInterface.enabled)return;
        resident.updateSolidWallTemperatures
        (
            fluidMesh, Tgas, mapper->fluidPatchIds()
        );
        if (particleContactPairIds.empty())
        {
            return;
        }

        List<scalarField> mappedWallEffusivity(fluidMesh.boundary().size());
        forAll(particleContactPairIds, contactI)
        {
            const label pairI = particleContactPairIds[contactI];
            const label fluidPatchI = mapper->fluidPatchIds()[pairI];
            const scalarField& solidWallTemperature =
                contactWallTemperature[contactI];
            scalarField solidWallEffusivity(solidWallTemperature.size());
            forAll(solidWallEffusivity, faceI)
            {
                const GpuReal Tw = GpuReal(solidWallTemperature[faceI]);
                const GpuReal rhoWall = properties->rho(Tw);
                const GpuReal cpWall = properties->Cp(Tw);
                const GpuReal kappaWall = properties->kappa(Tw);
                const GpuReal squaredEffusivity = rhoWall*cpWall*kappaWall;

                solidWallEffusivity[faceI] = std::sqrt(squaredEffusivity);
            }
            mappedWallEffusivity[fluidPatchI] =
                mapper->mapSolidScalarToFluid(pairI, solidWallEffusivity);
        }
        resident.updateParticleWallEffusivities
        (
            fluidMesh, mappedWallEffusivity, particleContactFluidPatchIds
        );
    }

    List<scalarField> fluidWallEmissivity() const
    {
        List<scalarField> result(fluidMesh.boundary().size());
        forAll(result, patchI)
        {
            result[patchI].setSize(fluidMesh.boundary()[patchI].size(), scalar(0));
        }
        forAll(mapper->fluidPatchIds(), pairI)
        {
            const label fluidPatchI = mapper->fluidPatchIds()[pairI];
            const label solidPatchI = mapper->solidPatchIds()[pairI];
            const scalarField solidTemperature
            (
                coupledPatchSurfaceTemperature(Tsolid(), solidPatchI)
            );
            scalarField solidEmissivity(solidTemperature.size());
            forAll(solidEmissivity, faceI)
            {
                solidEmissivity[faceI] = properties->emissivity
                (
                    solidTemperature[faceI]
                );
            }
            result[fluidPatchI] = mapper->mapSolidScalarToFluid
            (
                pairI, solidEmissivity
            );
        }
        return result;
    }

};

GpuSolidThermalCoupler::GpuSolidThermalCoupler
(
    Time& runTime,
    fvMesh& fluidMesh,
    GpuParticleResidentSolver& resident,
    const dictionary& couplingDictionary,
    const ThermalExchangeRestartState& validatedRestartState
)
:
    data_
    (
        new GpuSolidThermalCouplerData
        (
            runTime, fluidMesh, resident, couplingDictionary,
            validatedRestartState
        )
    )
{}

GpuSolidThermalCoupler::~GpuSolidThermalCoupler(){
    if(data_&&data_->thermalEvent)data_->resident.releaseAdvance();
}

void GpuSolidThermalCoupler::initialiseWallTemperatureBeforeFirstAdvance
(
    volScalarField& Tgas
)
{
    data_->mapSolidWallTemperatureToFluid(Tgas);
    if(!data_->threeRegion)data_->solidCandidateSolver->prepareResident(data_->Tsolid(),data_->resident.interfaceEnergyDeviceState(),data_->resident.deviceDiagnostics());
    else
    {
        const label auxiliaryPatchI=data_->solidInterfaceMapper->fluidPatchIds()[0];
        const label primaryPatchI=data_->solidInterfaceMapper->solidPatchIds()[0];
        const auto& auxiliaryPatch=data_->auxiliarySolidMesh->boundary()[auxiliaryPatchI];
        const auto& primaryPatch=data_->solidMesh->boundary()[primaryPatchI];
        const auto nearest=data_->solidInterfaceMapper->solidFaceForFluidFace(0);
        data_->solidContact.reset(new ugkp::gpu::SolidThermalContact);
        data_->solidContact->begin(std::vector<int>(nearest.begin(),nearest.end()),
            std::vector<double>(primaryPatch.deltaCoeffs().begin(),primaryPatch.deltaCoeffs().end()),
            std::vector<double>(auxiliaryPatch.deltaCoeffs().begin(),auxiliaryPatch.deltaCoeffs().end()),
            std::vector<double>(auxiliaryPatch.magSf().begin(),auxiliaryPatch.magSf().end()));
        const auto gasEnergy=data_->resident.interfaceEnergyDeviceState();
        const auto primaryEnergy=data_->solidContact->primaryEnergy(gasEnergy.interval);
        const auto auxiliaryEnergy=data_->solidContact->auxiliaryEnergy(gasEnergy.interval);
        const bool primaryPrepared=data_->solidCandidateSolver->prepareResident(data_->Tsolid(),gasEnergy,
            data_->resident.deviceDiagnostics(),primaryEnergy);
        const bool auxiliaryPrepared=data_->auxiliaryCandidateSolver->prepareResident(data_->TauxiliarySolid(),auxiliaryEnergy,
            data_->resident.deviceDiagnostics());
        if(primaryPrepared&&auxiliaryPrepared){
            auto& primary=data_->solidCandidateSolver->prepareResidentContact(primaryPatchI);
            auto& auxiliary=data_->auxiliaryCandidateSolver->prepareResidentContact(auxiliaryPatchI);
            data_->solidContactGraph.reset(new ugkp::gpu::SolidContactIterationGraph(primary,auxiliary,*data_->solidContact,
                {data_->solidInterfaceMaxIterations,GpuReal(data_->solidInterfaceTemperatureTolerance),GpuReal(data_->solidInterfaceEnergyTolerance)},1,gasEnergy.interval));
        }
    }
    data_->wallInitialised = true;
}

double GpuSolidThermalCoupler::nextCouplingTime() const
{
    const double completed=data_->writeState.committedState().completedSimulationTimeS;

    return ugkp::gpu::nextFullOrContactEvent(data_->couplingClock,
        data_->runTime.beginTime().value(),completed);
}

bool GpuSolidThermalCoupler::configureDeviceAdvance(volScalarField& Tgas){
    auto& d=*data_;
    if(!d.wallInitialised)initialiseWallTemperatureBeforeFirstAdvance(Tgas);


    if(!d.solidCandidateSolver->residentPrepared()||(d.threeRegion&&!d.solidContactGraph))return false;
    if(!d.thermalEvent){
        auto* handle=d.resident.thermalOwnerHandle();
        const auto checked=[](int code){if(code)solidFailure(ugkwpGpuResidentStrictLastError());};
        d.parentWall=d.solidCandidateSolver->prepareParentInterface(d.particleContactPairIds,d.mapper->size(),d.radiationEnabled);
        d.solidCandidateSolver->enqueueParentInterface(d.parentWall.producerStream,d.resident.deviceDiagnostics());
        checked(ugkp::thermal::prepareThermalEvent(handle,d.parentWall));
        ugkp::gpu::ThermalEventBindings bindings;
        bindings.diagnostics=d.resident.deviceDiagnostics();
        if(d.threeRegion)bindings.contact=d.solidContactGraph.get();else bindings.solid=d.solidCandidateSolver->residentIteration();
        bindings.preparedInputStreams={nullptr,d.parentWall.producerStream};
        bindings.beforeRadiation=[handle](auto graph,auto dependency,void* stream){
            return ugkp::thermal::appendThermalRadiationInputs(handle,graph,dependency,stream);
        };
        bindings.prepareInterface=[&d,handle,checked](auto graph,auto dependency,void* stream){
            return ugkp::gpu::appendThermalOperation(graph,dependency,stream,[&]{
                checked(ugkp::thermal::enqueueThermalInterface(handle,d.thermalEvent->deviceState(),
                    d.radiationEnabled?&d.parentRadiation:nullptr,stream));
            });
        };
        bindings.publishParticles=[&d,handle,checked](auto graph,auto dependency,void* stream){
            const auto published=ugkp::gpu::appendThermalOperation(graph,dependency,stream,[&]{
                checked(ugkp::thermal::enqueueThermalParticleEnergy(handle,d.parentRadiation,stream));
            });
            return ugkp::thermal::appendThermalParticleMoments(handle,graph,published,stream);
        };
        bindings.commit=[&d,handle,checked](auto graph,auto dependency,void* stream){
            return ugkp::gpu::appendThermalOperation(graph,dependency,stream,[&]{
                d.solidCandidateSolver->enqueueParentInterface(stream,d.resident.deviceDiagnostics());
                checked(ugkp::thermal::enqueueThermalWallState(handle,d.parentWall,stream));
                checked(ugkp::thermal::enqueueThermalLedgerReset(handle,stream));
            });
        };
        d.thermalEvent=std::make_shared<ugkp::gpu::ThermalEventGraph>(bindings);
    }
    const auto& saved=d.writeState.committedState();
    ugkp::gpu::ThermalEventState event;
    event.completedTime=saved.completedSimulationTimeS;
    event.previousTime=saved.previousExchangeSimulationTimeS;
    event.completedRadiationTime=saved.completedRadiationSimulationTimeS;
    event.sequence=saved.exchangeSequence;
    event.completedStep=saved.completedTimeIndex;
    event.clock=d.couplingClock;
    event.radiationEnabled=d.radiationEnabled;
    event.seedRadiation=d.seedRadiation;
    d.thermalEvent->setEvent(event);
    if(d.radiationEnabled){
        scalarField epsilon,mass,temperature,diameter;
        const auto resident=d.resident.radiationParticleDeviceState();
        List<scalarField> emissivity;
        if(resident.boundaryEmissivity){
            emissivity.setSize(d.fluidMesh.boundary().size());
            forAll(emissivity,p)emissivity[p].setSize(d.fluidMesh.boundary()[p].size(),scalar(0));
        }else emissivity=d.fluidWallEmissivity();
        const ParticleRadiationMaterialSnapshot snapshot{epsilon,mass,temperature,diameter,Tgas,emissivity,
            d.particleHeatFactor,d.couplingClock.radiationPeriod,
            d.resident.particleRadiationResponse(),resident};
        const auto parent=d.particleRadiationCoupler->prepareParent(snapshot,&d.thermalEvent->deviceState()->radiationInterval);
        d.thermalEvent->bindRadiation(*parent.radiation,*parent.material);d.parentRadiation=parent.material->deviceView();
    }
    d.resident.bindAdvanceExtension(d.thermalEvent);return true;
}
GpuThermalCouplingResult GpuSolidThermalCoupler::collectDeviceEvents(const ugkp::gpu::AdvanceState& advance){
    GpuThermalCouplingResult result;if(!advance.submissionThermalEvents)return result;
    auto& d=*data_;if(!d.thermalEvent)solidFailure("thermal parent was not prepared");
    const auto state=d.thermalEvent->collect();
    if(!state.committed)solidFailure("thermal parent result was not committed");
    d.solidCandidateSolver->acceptResidentContact();if(d.threeRegion)d.auxiliaryCandidateSolver->acceptResidentContact();
    if(advance.submissionRadiationEvents&&d.radiationEnabled)d.particleRadiationCoupler->acceptParentSolve();
    auto completed=d.writeState.committedState();completed.formatVersion=4;completed.initialState=false;
    completed.exchangeSequence=state.sequence;completed.previousExchangeSimulationTimeS=state.previousTime;
    completed.completedSimulationTimeS=state.completedTime;completed.completedRadiationSimulationTimeS=state.completedRadiationTime;
    completed.completedTimeIndex=state.completedStep;
    completed.gasWallLedgerConsumed=completed.particleWallLedgerConsumed=completed.particleRadiationApplied=true;
    completed.solidStateUpdated=completed.wallTemperatureUploaded=completed.particleMomentsRebuilt=true;
    d.writeState.commitPreparedExchange(completed);d.lastRadiationIntervalS=state.lastRadiationInterval;
    if(advance.submissionRadiationEvents)d.seedRadiation=false;
    result.heatEvents=advance.submissionThermalEvents;result.radiationEvents=advance.submissionRadiationEvents;
    result.completedCouplingTimeS=state.completedTime;
    result.coupled=true;result.radiationCoupled=advance.submissionRadiationEvents>0;
    result.elapsedCouplingTimeS=state.heatInterval;result.elapsedRadiationTimeS=result.radiationCoupled?state.lastRadiationInterval:0;
    return result;
}

GpuThermalCouplingResult GpuSolidThermalCoupler::exchangeIfDue
(
    Time& runTime,
    volScalarField& rho,
    volVectorField& rhoU,
    volScalarField& rhoE,
    volVectorField& U,
    volScalarField& p,
    volScalarField& Tgas,
    volScalarField& epsilonS,
    volVectorField& rhoUs,
    volScalarField& rhoEs,
    volScalarField& rhoDs,
    volScalarField& rhoHp,
    volVectorField& Us,
    volScalarField& theta,
    volScalarField& Tp,
    volScalarField& dMeanCell,
    bool finalExchange
)
{
    GpuThermalCouplingResult result;
    if (!data_->wallInitialised)
    {
        initialiseWallTemperatureBeforeFirstAdvance(Tgas);
    }
    const bool output=runTime.writeTime() || ugkp::gpu::reachedEventTime(runTime.value(),runTime.endTime().value(),runTime.deltaTValue());
    if (!output && !ugkp::gpu::reachedEventTime(runTime.value(),nextCouplingTime(),runTime.deltaTValue()))
    {
        return result;
    }
    const ThermalExchangeWriteDecision decision =
        data_->writeState.prepareWriteEvent
        (
            true, runTime.timeIndex(), runTime.value()
        );
    if (!decision.exchangeRequired)
    {
        return result;
    }
    const scalar deltaTExchange = decision.deltaTExchangeS;
    const scalar elapsedSinceRadiation =
        runTime.value()
      - data_->writeState.committedState()
            .completedRadiationSimulationTimeS;

    const bool radiationDue=data_->seedRadiation||ugkp::gpu::outputRelativeRadiationDue(data_->couplingClock,
        runTime.beginTime().value(),data_->writeState.committedState().completedRadiationSimulationTimeS,
        runTime.value(),output || finalExchange);
    bool commitPhaseStarted = false;

    try
    {
        scalarField particleMassInCellKg;
        scalarField particleRadiationEpsilonS;
        scalarField particleRadiationMeanTemperatureK;
        scalarField particleRadiationDiameterM;
        autoPtr<ParticleRadiationMaterialResult> radiation;
        if (radiationDue)
        {
            const auto residentRadiation=data_->resident.radiationParticleDeviceState();


            List<scalarField> emissivity;
            if(residentRadiation.boundaryEmissivity){
                emissivity.setSize(data_->fluidMesh.boundary().size());
                forAll(emissivity,p)emissivity[p].setSize(data_->fluidMesh.boundary()[p].size(),scalar(0));
            }else emissivity=data_->fluidWallEmissivity();
            const ParticleRadiationMaterialSnapshot radiationSnapshot
            {
                particleRadiationEpsilonS,
                particleMassInCellKg,
                particleRadiationMeanTemperatureK,
                particleRadiationDiameterM,
                Tgas,
                emissivity,
                data_->particleHeatFactor,
                elapsedSinceRadiation,
                data_->resident.particleRadiationResponse(),
                residentRadiation
            };
            radiation.reset
            (
                new ParticleRadiationMaterialResult
                (
                    data_->particleRadiationCoupler->solve(radiationSnapshot,false)
                )
            );
            data_->lastRadiationIntervalS=elapsedSinceRadiation;
        }



        scalarField compactRadiationEnergy;
        List<scalarField> solidEnergy,gradientEnergy;
        List<scalarField> gasHeatFlux;
        List<scalarField> depositedHeatFlux;
        List<scalarField> reflectedHeatFlux;
        List<scalarField> lensHeatFlux;
        ugkp::gpu::ThermalInterfaceEnergyDeviceView residentSolidEnergy;
        const bool residentSolid=data_->solidCandidateSolver->residentPrepared()&&(!data_->threeRegion||bool(data_->solidContactGraph));
        if(residentSolid){
            data_->resident.prepareInterfaceExchangeDevice(deltaTExchange,radiationDue?&radiation().resident:nullptr,
                radiationDue?elapsedSinceRadiation:0);
            residentSolidEnergy=data_->resident.interfaceEnergyDeviceState();
        }else data_->resident.previewInterfaceExchange
        (
            deltaTExchange, compactRadiationEnergy, solidEnergy,
            gasHeatFlux, depositedHeatFlux, reflectedHeatFlux, lensHeatFlux,
            radiationDue ? &radiation().resident : nullptr, &residentSolidEnergy,
            radiationDue?elapsedSinceRadiation:0,&gradientEnergy
        );
        autoPtr<GpuSolidThermalCandidate> solidCandidate;
        autoPtr<GpuSolidThermalCandidate> auxiliaryCandidate;
        if(residentSolid){
            if(data_->threeRegion){
                data_->solidContactGraph->enqueue(residentSolidEnergy.producerStream);
                data_->solidCandidateSolver->acceptResidentContact();data_->auxiliaryCandidateSolver->acceptResidentContact();
            }else data_->solidCandidateSolver->advanceResident(residentSolidEnergy.producerStream);
        }
        else if (!data_->threeRegion)
        {
            GpuSolidThermalCandidate candidate =
                data_->solidCandidateSolver->solveTemporarySolidCandidate
                (
                    data_->Tsolid(), solidEnergy, deltaTExchange, residentSolidEnergy,{},&gradientEnergy
                );
            solidCandidate.reset(new GpuSolidThermalCandidate(candidate));
        }
        else
        {
            const label auxiliaryPatchI =
                data_->solidInterfaceMapper->fluidPatchIds()[0];
            const label primaryPatchI =
                data_->solidInterfaceMapper->solidPatchIds()[0];
            const fvPatch& auxiliaryPatch =
                data_->auxiliarySolidMesh->boundary()[auxiliaryPatchI];
            const fvPatch& primaryPatch =
                data_->solidMesh->boundary()[primaryPatchI];
            if(!data_->solidContact)data_->solidContact.reset(new ugkp::gpu::SolidThermalContact);
            const auto nearest=data_->solidInterfaceMapper->solidFaceForFluidFace(0);
            data_->solidContact->begin(std::vector<int>(nearest.begin(),nearest.end()),
                std::vector<double>(primaryPatch.deltaCoeffs().begin(),primaryPatch.deltaCoeffs().end()),
                std::vector<double>(auxiliaryPatch.deltaCoeffs().begin(),auxiliaryPatch.deltaCoeffs().end()),
                std::vector<double>(auxiliaryPatch.magSf().begin(),auxiliaryPatch.magSf().end()));
            auto primaryState=data_->solidCandidateSolver->contactState(data_->Tsolid(),primaryPatchI,true);
            auto auxiliaryState=data_->auxiliaryCandidateSolver->contactState(data_->TauxiliarySolid(),auxiliaryPatchI,true);
            for(label interfaceIteration=0;interfaceIteration<max(label(1),data_->solidInterfaceMaxIterations);++interfaceIteration)
            {
                ugkp::gpu::ThermalInterfaceEnergyDeviceView primaryContactEnergy,auxiliaryContactEnergy;
                std::vector<double> primaryAudit,auxiliaryAudit;
                data_->solidContact->evaluate(primaryState,auxiliaryState,deltaTExchange,
                    primaryContactEnergy,auxiliaryContactEnergy,primaryAudit,auxiliaryAudit);


                List<scalarField> auxiliaryEnergyList(1),primaryEnergy(data_->mapper->size()+1);
                auxiliaryEnergyList[0].setSize(auxiliaryAudit.size());std::copy(auxiliaryAudit.begin(),auxiliaryAudit.end(),auxiliaryEnergyList[0].begin());
                forAll(solidEnergy,pairI)primaryEnergy[pairI]=solidEnergy[pairI];
                primaryEnergy.last().setSize(primaryAudit.size());std::copy(primaryAudit.begin(),primaryAudit.end(),primaryEnergy.last().begin());
                GpuSolidThermalCandidate nextAuxiliary=data_->auxiliaryCandidateSolver->solveTemporarySolidCandidate
                    (data_->TauxiliarySolid(),auxiliaryEnergyList,deltaTExchange,auxiliaryContactEnergy);
                GpuSolidThermalCandidate nextPrimary=data_->solidCandidateSolver->solveTemporarySolidCandidate
                    (data_->Tsolid(),primaryEnergy,deltaTExchange,residentSolidEnergy,primaryContactEnergy,&gradientEnergy);
                primaryState=data_->solidCandidateSolver->contactState(data_->Tsolid(),primaryPatchI,false);
                auxiliaryState=data_->auxiliaryCandidateSolver->contactState(data_->TauxiliarySolid(),auxiliaryPatchI,false);
                const auto convergence=data_->solidContact->convergence(primaryState,auxiliaryState);
                auxiliaryCandidate.reset(new GpuSolidThermalCandidate(nextAuxiliary));
                solidCandidate.reset(new GpuSolidThermalCandidate(nextPrimary));
                if(convergence.temperatureChange<=data_->solidInterfaceTemperatureTolerance
                    &&convergence.energyDifference/convergence.energyScale<=data_->solidInterfaceEnergyTolerance)break;
                if(interfaceIteration+1==max(label(1),data_->solidInterfaceMaxIterations)){
                    solidHostWarning(ugkp::diagnostics::Code::AccuracyResidual,36023,data_->fluidMesh,
                        "solid contact iteration budget exhausted; computed candidates retained",
                        convergence.temperatureChange,data_->solidInterfaceTemperatureTolerance);
                    solidHostWarning(ugkp::diagnostics::Code::ConservationResidual,36024,data_->fluidMesh,
                        "solid contact endpoint energy mismatch",convergence.energyDifference/convergence.energyScale,
                        data_->solidInterfaceEnergyTolerance);
                }
            }
        }

        commitPhaseStarted = true;
        if (radiationDue)
        {
            data_->resident.applyParticleRadiationDeviceEnergy(radiation().resident);

        }
        if(radiationDue)data_->resident.commitInterfaceRadiation();
        data_->resident.resetGasWallEnergy();
        data_->resident.resetParticleWallHeatLedgers();
        if(!residentSolid){
        data_->gasConvectiveWallHeatFlux->primitiveFieldRef() = scalar(0);
        forAll(data_->gasConvectiveWallHeatFlux->boundaryField(), patchI)
        {
            data_->gasConvectiveWallHeatFlux->boundaryFieldRef()[patchI] =
                scalar(0);
        }
        forAll(data_->mapper->fluidPatchIds(), pairI)
        {
            const label patchI = data_->mapper->fluidPatchIds()[pairI];
            auto& flux =
                data_->gasConvectiveWallHeatFlux->boundaryFieldRef()[patchI];
            flux = gasHeatFlux[pairI];
        }
        data_->particleStuckWallHeatFlux->primitiveFieldRef() = scalar(0);
        data_->particleReflectedWallHeatFlux->primitiveFieldRef() = scalar(0);
        data_->particleLensWallHeatFlux->primitiveFieldRef() = scalar(0);
        forAll(data_->particleStuckWallHeatFlux->boundaryField(), patchI)
        {
            data_->particleStuckWallHeatFlux->boundaryFieldRef()[patchI] =
                scalar(0);
            data_->particleReflectedWallHeatFlux->boundaryFieldRef()[patchI] =
                scalar(0);
            data_->particleLensWallHeatFlux->boundaryFieldRef()[patchI] =
                scalar(0);
        }
        forAll(data_->mapper->fluidPatchIds(), pairI)
        {
            const label patchI = data_->mapper->fluidPatchIds()[pairI];
            data_->particleStuckWallHeatFlux->boundaryFieldRef()[patchI] =
                depositedHeatFlux[pairI];
            data_->particleReflectedWallHeatFlux->boundaryFieldRef()[patchI] =
                reflectedHeatFlux[pairI];
            data_->particleLensWallHeatFlux->boundaryFieldRef()[patchI] =
                lensHeatFlux[pairI];
        }
        data_->solidCandidateSolver->publishSolidCandidate
        (
            solidCandidate(), data_->Tsolid()
        );
        }
        if (data_->threeRegion&&!residentSolid)
        {
            data_->auxiliaryCandidateSolver->publishSolidCandidate
            (
                auxiliaryCandidate(), data_->TauxiliarySolid()
            );
        }
        if(residentSolid&&runTime.writeTime()){
            data_->solidCandidateSolver->publishResident(data_->Tsolid());
            if(data_->threeRegion)data_->auxiliaryCandidateSolver->publishResident(data_->TauxiliarySolid());
        }
        data_->mapSolidWallTemperatureToFluid(Tgas);
        if (radiationDue)
        {
            data_->resident.refreshParticleEnthalpyAfterRadiation();
        }

        if (runTime.writeTime())
        {
            data_->resident.downloadToHostMirror
            (
                runTime, rho, rhoU, rhoE, U, p, Tgas, epsilonS, rhoUs, rhoEs,
                rhoDs, rhoHp, Us, theta, Tp, dMeanCell, true
            );
        }
        ThermalExchangeRestartState completed =
            data_->writeState.committedState();
        completed.formatVersion = 4;
        completed.initialState = false;
        completed.exchangeSequence = decision.exchangeSequence;
        completed.previousExchangeSimulationTimeS =
            data_->writeState.committedState().completedSimulationTimeS;
        completed.completedSimulationTimeS = decision.simulationTimeS;
        if (radiationDue)
        {
            completed.completedRadiationSimulationTimeS =
                decision.simulationTimeS;
        }
        completed.completedTimeIndex = decision.timeIndex;
        completed.gasWallLedgerConsumed = true;
        completed.particleWallLedgerConsumed = true;
        completed.particleRadiationApplied = true;
        completed.solidStateUpdated = true;
        completed.wallTemperatureUploaded = true;
        completed.particleMomentsRebuilt = true;
        data_->writeState.commitPreparedExchange(completed);
        if(radiationDue)data_->seedRadiation=false;
        result.heatEvents=1;result.radiationEvents=radiationDue?1:0;
        result.completedCouplingTimeS=completed.completedSimulationTimeS;
        result.coupled = true;
        result.radiationCoupled = radiationDue;
        result.elapsedCouplingTimeS = deltaTExchange;
        result.elapsedRadiationTimeS =
            radiationDue ? elapsedSinceRadiation : scalar(0);
        return result;
    }
    catch (...)
    {
        if (!commitPhaseStarted && data_->writeState.hasPendingExchange())
        {
            data_->writeState.cancelPreparedExchange();
        }
        throw;
    }
}

void GpuSolidThermalCoupler::finishWrites()
{
    auto& worker=data_->outputWorker;
    if(!worker.valid())return;
    try{worker.get();}
    catch(const ugkp::diagnostics::RecordedFailure&){throw;}
    catch(const std::exception& e){
        using namespace ugkp::diagnostics;
        throw RecordedFailure(makeRecord(Code::OutputData,42004,42),
            {42004,__FILE__,__func__,__LINE__,e.what()});
    }
}

label GpuSolidThermalCoupler::persistAtWriteTime
(
    Time& runTime,
    volScalarField& rho,
    volVectorField& rhoU,
    volScalarField& rhoE,
    volVectorField& U,
    volScalarField& p,
    volScalarField& Tgas,
    volScalarField& epsilonS,
    volVectorField& rhoUs,
    volScalarField& rhoEs,
    volScalarField& rhoDs,
    volScalarField& rhoHp,
    volVectorField& Us,
    volScalarField& theta,
    volScalarField& Tp,
    volScalarField& dMeanCell,
    const bool thermalCouplingWrite,
    const std::function<void()>& onFrozen
)
{
    finishWrites();
    mkDir(runTime.timePath());
    const int particleCount=data_->frozenRestart.freeze(data_->resident.thermalOwnerHandle());
    const bool saveWarm=data_->particleRadiationCoupler.valid();
    if(saveWarm)data_->particleRadiationCoupler->freezeWarmStart(data_->frozenRadiation,data_->frozenRestart.producerStream());
    std::promise<FrozenThermalOutput> fieldsReady;
    const std::string directory=runTime.timePath();
    data_->outputWorker=writeFrozenThermalOutput(directory,data_->frozenRestart,
        saveWarm?&data_->frozenRadiation:nullptr,fieldsReady.get_future());


    if
    (
        data_->thermalEvent || !runTime.writeTime()
     || data_->writeState.committedState().completedSimulationTimeS
        != runTime.value()
    )
    {
        data_->resident.downloadToHostMirror
        (
            runTime, rho, rhoU, rhoE, U, p, Tgas, epsilonS, rhoUs, rhoEs,
            rhoDs, rhoHp, Us, theta, Tp, dMeanCell, true
        );
    }
    if(data_->solidCandidateSolver->residentAdvanced()){
        data_->solidCandidateSolver->publishResident(data_->Tsolid());
        if(data_->threeRegion&&data_->solidContactGraph)data_->auxiliaryCandidateSolver->publishResident(data_->TauxiliarySolid());


        List<scalarField> gas,deposited,reflected,lens;
        data_->resident.collectInterfaceExchange(gas,deposited,reflected,lens);
        data_->gasConvectiveWallHeatFlux->primitiveFieldRef()=scalar(0);
        data_->particleStuckWallHeatFlux->primitiveFieldRef()=scalar(0);
        data_->particleReflectedWallHeatFlux->primitiveFieldRef()=scalar(0);
        data_->particleLensWallHeatFlux->primitiveFieldRef()=scalar(0);
        forAll(data_->gasConvectiveWallHeatFlux->boundaryField(),p){
            data_->gasConvectiveWallHeatFlux->boundaryFieldRef()[p]=scalar(0);
            data_->particleStuckWallHeatFlux->boundaryFieldRef()[p]=scalar(0);
            data_->particleReflectedWallHeatFlux->boundaryFieldRef()[p]=scalar(0);
            data_->particleLensWallHeatFlux->boundaryFieldRef()[p]=scalar(0);
        }
        forAll(data_->mapper->fluidPatchIds(),i){const label p=data_->mapper->fluidPatchIds()[i];
            data_->gasConvectiveWallHeatFlux->boundaryFieldRef()[p]=gas[i];
            data_->particleStuckWallHeatFlux->boundaryFieldRef()[p]=deposited[i];
            data_->particleReflectedWallHeatFlux->boundaryFieldRef()[p]=reflected[i];
            data_->particleLensWallHeatFlux->boundaryFieldRef()[p]=lens[i];
        }
    }
    ThermalExchangeRestartState completed =
        data_->writeState.committedState();
    completed.formatVersion = 4;
    const PendingWallEnergyLedgerSnapshot pendingWallEnergy =
        data_->pendingWallEnergySnapshot(completed);
    const std::pair<fileName, fileName> preparedPendingWallEnergy =
        data_->writePendingWallEnergyTemporary(pendingWallEnergy);
    IOdictionary stateObject
    (
        IOobject
        (
            ThermalRestartPreflight::stateObjectName(),
            runTime.timeName(), runTime,
            IOobject::NO_READ, IOobject::NO_WRITE, false
        ),
        ThermalRestartPreflight::stateDictionary(completed)
    );
    if(data_->lastRadiationIntervalS>0){
        const auto radiation=data_->particleRadiationCoupler->collectBoundaryEnergy();
        data_->particleRadiationWallHeatFlux->primitiveFieldRef()=scalar(0);
        forAll(data_->particleRadiationWallHeatFlux->boundaryField(),patchI)
            data_->particleRadiationWallHeatFlux->boundaryFieldRef()[patchI]=scalar(0);
        forAll(data_->mapper->fluidPatchIds(),pairI){
            const label patchI=data_->mapper->fluidPatchIds()[pairI];
            auto& flux=data_->particleRadiationWallHeatFlux->boundaryFieldRef()[patchI];
            const auto& energy=radiation[patchI];
            const auto& area=data_->fluidMesh.magSf().boundaryField()[patchI];
            forAll(flux,faceI)flux[faceI]=energy[faceI]/(area[faceI]*data_->lastRadiationIntervalS);
        }
    }
    data_->mapSolidWallTemperatureToFluid(Tgas,true);
    data_->resident.downloadSharedGasSpecies(rho);


    if(onFrozen)onFrozen();
    FrozenThermalOutput output;
    SnapshotFileOperation::Capture capture(output.fields);
    output.manifest=freezeFoamFile(stateObject,runTime.writeFormat(),runTime.writeVersion(),runTime.writeCompression());
    const bool fieldWriteSucceeded =
        thermalCouplingWrite && !runTime.writeTime()
      ? runTime.writeNow()
      : runTime.write();
    if (!fieldWriteSucceeded)
    {
        FatalIOErrorInFunction(runTime.controlDict())
            << "ordinary OpenFOAM field write failed during thermal persistence; time="
            << runTime.timeName() << exit(FatalIOError);
    }
    ugkp::precision::writeRestartPrecision(directory);
    output.temporaryLedger=preparedPendingWallEnergy.first;
    output.ledger=preparedPendingWallEnergy.second;
    fieldsReady.set_value(std::move(output));
    return particleCount;
}

}
}

#endif

#pragma once

#include "../gasTransport/GasStateView.H"
#include "../gasTransport/GasPseudoTime.H"
#include "../gasTransport/GasPoreGeometry.H"
#include "../gasTransport/GasCapabilities.H"
#include "../gasTransport/GasGeometryValidation.H"
#include "../chemistry/LocalStiffIntegrator.H"

namespace ugkwp
{

template<class GasState>
using GasChemistryStateReal = typename std::remove_pointer
<decltype(std::declval<GasState>().rho)>::type;

namespace gasChemistryAdapterDetail
{

template<class State>
UGKWP_GAS_HD inline ChemistryStatus recordFailure
(
    State& state,
    const int cell,
    const ChemistryStatus status,
    const bool unavailable=true
) noexcept
{
    auto& species=state.gasSpecies;
    using namespace ugkp::diagnostics;
    const bool warning=gasChemistryDetail::hasUsableChemistryResult(status);
    const Code code=warning
        ?(status.code==ChemistryCode::ConservationFailure?Code::ConservationResidual:Code::AccuracyResidual)
        :(status.code==ChemistryCode::InvalidModel?Code::MissingOperator:
          (status.code==ChemistryCode::NonFiniteInput || status.thermoCode==ThermoStatus::NonFiniteInput?Code::NonFinite:Code::InvalidPhysicalState));
    auto record=makeRecord(code,2201,22,0,EntityKind::Cell,cell,status.reaction,
        status.observed,status.reference,status.observed,
        warning?(status.code==ChemistryCode::ConservationFailure?Quantity::Conservation:Quantity::Accuracy):
        (status.code==ChemistryCode::SingularJacobian?Quantity::LinearSystem:
         status.code==ChemistryCode::TemperatureFailure?Quantity::Temperature:
         status.code==ChemistryCode::InvalidComposition?Quantity::MassFraction:Quantity::Unspecified));
    record.metadata=static_cast<std::uint32_t>(status.code)&detailCodeMask;
    const auto& linear=status.linearFailure;
    if(linear.quantity!=DenseLinearQuantity::None)
    {
        const bool zero=linear.quantity==DenseLinearQuantity::Pivot || linear.quantity==DenseLinearQuantity::RowScale;
        const Code linearCode=!gasFinite(linear.value)?Code::NonFinite:
            (zero?Code::ZeroDenominator:Code::InvalidPhysicalState);

        record=makeRecord(linearCode,2207,22,0,EntityKind::Cell,cell,linear.row,
            linear.value,linear.column,linear.value,Quantity::LinearSystem);
        record.metadata=static_cast<std::uint32_t>(linear.quantity);
    }
    if(warning)recordWarning(state.diagnostics,record);
    else recordFatal(state.diagnostics,record);
    if (cell>=0 && cell<state.nCells)
    {
        if(species.chemistryStatus)species.chemistryStatus[cell]=status;
        if(!warning && species.cellStatus)
            species.cellStatus[cell]=int(unavailable?GasTransportCode::InvalidStorage:GasTransportCode::ChemistryFailure);
    }
    return status;
}

}

template<class GasState, class Time>
UGKWP_GAS_HD inline ChemistryStatus advanceGasChemistryCell
(
    GasState& state,
    const int cell,
    const Time chemicalInterval,
    const GasChemistryStateReal<GasState> stageVolume,
    const bool nativeRefinement=false,
    bool* evaluated=nullptr
) noexcept
{
    if(evaluated)*evaluated=false;
    ChemistryStatus status;
    if constexpr (GasStateTraits<GasState>::speciesCount == 0)
    {

        if(evaluated)*evaluated=true;
        return status;
    }
    else
    {
        using StorageReal = GasChemistryStateReal<GasState>;
        using Real = GasEnergyScalar<GasState>;
        constexpr int Ns = GasStateTraits<GasState>::speciesCount;
        auto& species = state.gasSpecies;
        auto thermo=species.thermo;thermo.diagnostics=state.diagnostics;
        if (species.mode == GasMode::SingleLegacy
            || species.mode == GasMode::MixtureFrozen)
        {
            if(evaluated)*evaluated=true;
            return status;
        }

        (void)nativeRefinement;
        using namespace ugkp::diagnostics;
        if(hasFatal(state.diagnostics)){status.code=ChemistryCode::NonFiniteInput;return status;}
        if(cell<0 || cell>=state.nCells)
        {
            recordFatal(state.diagnostics,makeRecord(Code::InvalidIndex,2202,22,0,EntityKind::Cell,cell,-1,cell,state.nCells,0,Quantity::Index));
            status.code=ChemistryCode::InvalidComposition;return status;
        }
        if (!species.rho || !species.cellStatus
            || !state.rho || !state.rhoUx || !state.rhoUy || !state.rhoUz
            || !state.rhoE)
        {
            status.code = ChemistryCode::InvalidModel;
            return gasChemistryAdapterDetail::recordFailure(state, cell, status);
        }

        const Time interval = chemicalInterval;
        const bool badInterval=!gasFinite(interval)||interval<Time(0);
        if (badInterval || !gasFinite(stageVolume) || stageVolume<=StorageReal(0))
        {
            const Real v=badInterval ? Real(interval) : Real(stageVolume);
            status.code = !gasFinite(v)?ChemistryCode::NonFiniteInput:ChemistryCode::InvalidComposition;
            recordFatal(state.diagnostics,makeRecord(!gasFinite(v)?Code::NonFinite:
                (v==Real(0)?Code::ZeroDenominator:Code::InvalidPhysicalState),2203,22,0,
                EntityKind::Cell,cell,-1,v,0,0,badInterval?Quantity::Unspecified:Quantity::Denominator));
            return status;
        }
        const Real density=state.rho[cell];
        if (!gasFinite(density) || density<=Real(0))
        {
            recordFatal(state.diagnostics,makeRecord(!gasFinite(density)?Code::NonFinite:
                (density==Real(0)?Code::ZeroDenominator:Code::InvalidPhysicalState),10031,22,0,
                EntityKind::Cell,cell,-1,density,0,0,Quantity::Density));
            status.code=ChemistryCode::InvalidComposition;
            return status;
        }
        ClosedReactorInput<Real,Ns> input;
        input.totalMass=density*stageVolume;
        input.volume=stageVolume;
        Real densitySum=0;
        for(int k=0;k<Ns;++k)
        {
            const Real q=species.rho[k*state.nCells+cell];
            if (!gasFinite(q) || q<Real(0))
            {
                recordFatal(state.diagnostics,makeRecord(!gasFinite(q)?Code::NonFinite:Code::InvalidPhysicalState,
                    2205,22,0,EntityKind::Cell,cell,k,q,density,q,Quantity::Density));
                status.code=ChemistryCode::InvalidComposition;
                return status;
            }
            densitySum+=q;
            input.speciesMass[k]=q*stageVolume;
        }
        const Real tolerance=Real(species.densityClosureTolerance)*density;
        if (!gasFinite(densitySum) || !gasFinite(tolerance) || tolerance<Real(0)
            || gasThermoDetail::absValue(densitySum-density)>tolerance)
        {
            recordFatal(state.diagnostics,makeRecord(Code::InvalidPhysicalState,10038,22,0,
                EntityKind::Cell,cell,-1,densitySum,density,densitySum,Quantity::Conservation));
            status.code=ChemistryCode::InvalidComposition;
            return status;
        }
        const Real ux = Real(state.rhoUx[cell])/density;
        const Real uy = Real(state.rhoUy[cell])/density;
        const Real uz = Real(state.rhoUz[cell])/density;
        const Real kineticDensity = Real(0.5)*density*(ux*ux + uy*uy + uz*uz);
        input.internalEnergy = (state.rhoE[cell] - kineticDensity)*stageVolume;

        if (!gasFinite(ux) || !gasFinite(uy) || !gasFinite(uz)
            || !gasFinite(input.internalEnergy))
        {
            status.code = ChemistryCode::NonFiniteInput;
            const int component=!gasFinite(ux)?0:(!gasFinite(uy)?1:(!gasFinite(uz)?2:3));
            const Real value=component==0?ux:(component==1?uy:(component==2?uz:input.internalEnergy));
            recordFatal(state.diagnostics,makeRecord(Code::NonFinite,2208,22,0,EntityKind::Cell,cell,component,value));
            return status;
        }

        ClosedReactorResult<Real, Ns> result;
        bool reactorAvailable=false;
        status = advanceClosedReactor
        (
            input, interval, thermo, species.mechanism,
            castChemistryControls<Real>(species.chemistryControls), result, &reactorAvailable
        );
        if (!reactorAvailable)
            return gasChemistryAdapterDetail::recordFailure
            (
                state, cell, status
            );
        // The stiff solve already uses a conservative stoichiometric basis.
        // Preserve unchanged (in particular inert) partial densities bitwise.
        // Reject a real imbalance before closing representation error on the
        // largest changing component. Never distribute it over trace species.
        if (interval!=Time(0))
        {
            StorageReal candidate[Ns];
            Real sum=0,activeBefore=0,activeAfter=0,largest=-1;
            int carrier=-1,changed=0;
            for(int k=0;k<Ns;++k)
            {
                const StorageReal old=species.rho[k*state.nCells+cell];
                const StorageReal q=result.speciesMass[k]==input.speciesMass[k]
                    ?old:StorageReal(result.speciesMass[k]/stageVolume);
                if (!gasFinite(q)||q<StorageReal(0))
                {
                    recordFatal(state.diagnostics,makeRecord(!gasFinite(q)?Code::NonFinite:Code::InvalidPhysicalState,
                        2206,22,0,EntityKind::Cell,cell,k,q,density,q,Quantity::Density));
                    status.code=ChemistryCode::InvalidComposition;
                    return status;
                }
                candidate[k]=q;
                sum+=q;
                if (q!=old)
                {
                    ++changed;
                    activeBefore+=old;
                    activeAfter+=q;
                    if (q>largest){carrier=k;largest=q;}
                }
            }
            if (!gasFinite(sum) || gasThermoDetail::absValue(sum-density)>tolerance
                || gasThermoDetail::absValue(activeAfter-activeBefore)>tolerance)
            {
                recordFatal(state.diagnostics,makeRecord(Code::InvalidPhysicalState,2204,22,0,
                    EntityKind::Cell,cell,-1,sum,density,sum,Quantity::Conservation));
                status.code=ChemistryCode::InvalidComposition;
                return status;
            }
            if(changed>1 && activeAfter!=activeBefore)
            {
                Real others=0;
                for(int k=0;k<Ns;++k)
                    if(k!=carrier && candidate[k]!=species.rho[k*state.nCells+cell])others+=candidate[k];
                const StorageReal replacement=StorageReal(activeBefore-others);
                if(!gasFinite(replacement)||replacement<StorageReal(0)
                    ||gasThermoDetail::absValue(Real(replacement)-largest)>tolerance)
                {
                    recordFatal(state.diagnostics,makeRecord(Code::InvalidPhysicalState,10037,22,0,
                        EntityKind::Cell,cell,carrier,replacement,largest,replacement,Quantity::Conservation));
                    status.code=ChemistryCode::InvalidComposition;
                    return status;
                }
                for(int k=0;k<Ns;++k)if(k==carrier)candidate[k]=replacement;
            }
            for(int k=0;k<Ns;++k)species.rho[k*state.nCells+cell]=candidate[k];
        }
        if(species.chemistryStatus)species.chemistryStatus[cell] = status;
        if(evaluated)*evaluated=true;
        if(!status)return gasChemistryAdapterDetail::recordFailure(state,cell,status,false);
        return status;
    }
}

template<class GasState,class Time,class Volumes>
UGKWP_GAS_HD inline ChemistryStatus advanceGasChemistryCellWithVolumes
(GasState& state,int cell,Time interval,Volumes volumes,
 bool nativeRefinement=false,bool* evaluated=nullptr) noexcept
{
    if(evaluated)*evaluated=false;
    if constexpr(GasStateTraits<GasState>::speciesCount==0){if(evaluated)*evaluated=true;return ChemistryStatus{};}
    else {
        auto& species=state.gasSpecies;
        if(species.mode==GasMode::SingleLegacy || species.mode==GasMode::MixtureFrozen)
        {if(evaluated)*evaluated=true;return ChemistryStatus{};}
        if(cell<0 || cell>=state.nCells){
            using namespace ugkp::diagnostics;
            recordFatal(state.diagnostics,makeRecord(Code::InvalidIndex,10039,22,0,EntityKind::Cell,cell,-1,cell,state.nCells,0,Quantity::Index));
            ChemistryStatus status;status.code=ChemistryCode::InvalidComposition;return status;
        }
        if(!volumes){ChemistryStatus status;status.code=ChemistryCode::InvalidModel;
            return gasChemistryAdapterDetail::recordFailure(state,cell,status);}
        // Densities are intrinsic. Use the opening paired with this state,
        // including the updated parcel volume on the second split stage.
        const auto aperture=gasCellAperture(state,cell);
        if (!(aperture>0 && aperture<=1))
        {
            using namespace ugkp::diagnostics;
            recordFatal(state.diagnostics,makeRecord(gasFinite(aperture)?Code::InvalidPhysicalState:Code::NonFinite,
                10032,22,0,EntityKind::Cell,cell,-1,aperture,1,aperture,Quantity::Denominator));
            ChemistryStatus status;status.code=ChemistryCode::InvalidComposition;return status;
        }
        return advanceGasChemistryCell(state,cell,interval,volumes[cell]*aperture,nativeRefinement,evaluated);
    }
}

}

#if defined(__CUDACC__)

template<class GasState, class Time,class Volumes>
__global__ void advanceGasChemistryKernel
(
    GasState* state,
    const Time chemicalInterval,
    const Volumes stageVolumes,
    const bool nativeRefinement=false
)
{
    if (!state) return;
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    const int cell = blockIdx.x*blockDim.x + threadIdx.x;
    if (cell >= state->nCells) return;

    const Time localInterval=ugkwp::gasCellTimeStep(*state,cell,chemicalInterval);
    ugkwp::advanceGasChemistryCellWithVolumes(*state, cell, localInterval, stageVolumes, nativeRefinement);
}
#endif

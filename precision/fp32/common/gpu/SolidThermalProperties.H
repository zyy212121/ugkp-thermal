#include <future>
#ifndef UGKP_GPU_SOLID_THERMAL_PROPERTIES_H
#define UGKP_GPU_SOLID_THERMAL_PROPERTIES_H
#include "SolidThermalMath.H"
#include "FixedGradientBoundary.H"
#include "ThermalInterfaceDeviceView.H"
#include "SolidThermalConvergence.H"
#include "ExecutionGraph.H"
#include <memory>
#include <limits>
#include <vector>
namespace ugkp { namespace diagnostics { struct DeviceContext; } namespace gpu {
struct SolidThermalDeviceFields {
    const GpuReal* capacity=nullptr;
    const GpuReal* conductivity=nullptr;
    int count=0;
    void* readyStream=nullptr;
};
struct ThermalPropertyDiagnostic {int firstError=-1,firstExtrapolation=-1;ThermalPropertyStatus error,extrapolation;};
using SolidThermalConvergence=SolidThermalConvergenceFields<GpuReal>;
struct SolidThermalIterationControls {
    int maximumIterations=1;
    bool aitken=false;
    GpuReal relativeTolerance=0,energyAbsoluteTolerance=0,energyRelativeTolerance=0;
    GpuReal initialRelaxation=1,minimumRelaxation=0,maximumRelaxation=1,small=std::numeric_limits<GpuReal>::min();
};
struct SolidThermalIteration {
    int iteration=0;
    bool converged=false,stagnated=false,valid=true;
    GpuReal previousRelaxation=1,relaxation=1;double interval=0;
    SolidThermalConvergence convergence;
    ScaledThermalSum energyResidual,energyLimit;
};
class SolidThermalProperties {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    SolidThermalProperties(const ThermalPropertyTable* tables,const double* knots,int count);
    SolidThermalProperties(const ThermalPropertyDeviceTable* tables,const GpuReal* knots,int count);
    ~SolidThermalProperties();
    SolidThermalProperties(const SolidThermalProperties&)=delete;
    SolidThermalProperties& operator=(const SolidThermalProperties&)=delete;

    double relax(double* current,const double* previous,int count,bool havePrevious,
        double relaxation,double minimum,double maximum,double small);
    GpuReal relaxResident(GpuReal* deviceCurrent,const GpuReal* devicePrevious,int count,bool havePrevious,
        GpuReal relaxation,GpuReal minimum,GpuReal maximum,GpuReal small,void* ownerStream);
    void setCellAnchors(const double* temperatures,int count);
    void setResidentCellAnchors(const GpuReal* temperatures,int count,void* ownerStream);
    const GpuReal* deviceCellAnchors() const;
    void setConvergenceBoundary(const std::vector<int>& surfacePropertyIndex,const std::vector<double>& initialTemperature);
    ThermalPropertyDiagnostic diagnostic() const;
    SolidThermalConvergence convergence(int cells,int surfaceProperties,const GpuReal* volume,
        const GpuReal* boundaryFlux,const GpuReal* boundaryTemperature,const GpuReal* gradient,
        const GpuReal* energy,const GpuReal* area,const GpuReal* appliedConductivity,double interval,void* ownerStream,FixedGradientBoundary wall={});
    void evaluateResidentCells(const std::vector<ThermalPropertyQuery>& boundaryQueries,
        const GpuReal* deviceTemperature,const GpuReal* devicePrevious,int cells,unsigned fields,bool cellsFirst,
        void* ownerStream,std::vector<ThermalPropertyResult>& results,
        const GpuReal* deviceBoundaryTemperature=nullptr,const std::vector<int>* boundarySources=nullptr,bool download=true,FixedGradientBoundary wall={});
    SolidThermalDeviceFields deviceFields() const;


    int prepareResidentEvaluation(const std::vector<ThermalPropertyQuery>& boundaryQueries,
        const std::vector<int>& boundarySources,int cells,unsigned fields,bool cellsFirst,int plan=-1);
    void enqueueResidentEvaluation(int plan,const GpuReal* temperature,const GpuReal* previous,
        const GpuReal* boundaryTemperature,void* executionStream,const SolidThermalIteration* iteration=nullptr,
        const GpuReal* offsets=nullptr,const GpuReal* initialOffsets=nullptr,const GpuReal* previousOffsets=nullptr,GpuReal* storage=nullptr,
        const GpuReal* offsetLow=nullptr,const GpuReal* previousLow=nullptr,FixedGradientBoundary wall={},const GpuReal* cellRemainder=nullptr);
    void prepareResidentIteration(int cells);
    void enqueueTemperatureIncrement(CompensatedField<GpuReal> offsets,CompensatedField<GpuReal> previousOffsets,
        CompensatedField<GpuReal> correction,GpuReal* temperature,GpuReal* remainder,int count,
        SolidThermalIteration*,const SolidThermalIterationControls&,void* executionStream);
    const SolidThermalConvergence* enqueueResidentConvergence(int cells,int surfaceProperties,const GpuReal* volume,
        const GpuReal* boundaryFlux,const GpuReal* boundaryTemperature,const GpuReal* gradient,
        const GpuReal* energy,const GpuReal* area,const GpuReal* appliedConductivity,double interval,void* executionStream,const double* deviceInterval=nullptr,FixedGradientBoundary wall={});
    void enqueueResidentDiagnostic(diagnostics::DeviceContext*,void* executionStream);
    void enqueueResidentAnchors(const GpuReal* temperature,const GpuReal* boundaryTemperature,int cells,void* executionStream);
    ThermalSolidContactDeviceView prepareResidentContact(const std::vector<int>& cells);
    ThermalSolidContactDeviceView residentContact() const;
    void enqueueResidentContact(const GpuReal* temperature,diagnostics::DeviceContext*,void* executionStream);
    ThermalSolidContactDeviceView contactState(const std::vector<int>& cells,const GpuReal* temperature,void* stream,
        std::vector<ThermalPropertyResult>& status);
    ThermalInterfaceStateDeviceView prepareResidentInterface(const std::vector<int>& boundaryFaces,
        const std::vector<int>& contactEnabled,bool includeEmissivity=false);
    ThermalInterfaceStateDeviceView residentInterface()const;
    void enqueueResidentInterface(const GpuReal* boundaryTemperature,diagnostics::DeviceContext*,void* stream,FixedGradientBoundary wall={});
    ThermalInterfaceStateDeviceView interfaceState(const std::vector<int>& boundaryFaces,
        const std::vector<int>& contactEnabled,const GpuReal* boundaryTemperature,void* ownerStream,
        std::vector<ThermalPropertyResult>& status,bool includeEmissivity=false,
        diagnostics::DeviceContext* diagnosticContext=nullptr,void* diagnosticStream=nullptr,FixedGradientBoundary wall={});
    void evaluate(const std::vector<ThermalPropertyQuery>& queries,std::vector<ThermalPropertyResult>& results,
        const GpuReal* deviceTemperature=nullptr,int cellOffset=0,int cellCount=0,void* ownerStream=nullptr);
};
class ImplicitDiffusion;
class SparseConjugateGradient;
struct SolidThermalResidentProblem {
    int cells=0,surfaceProperties=0,coefficientPlan=0,convergencePlan=0;
    double interval=0;
    const double* deviceInterval=nullptr;
    SolidThermalIterationControls controls;
    diagnostics::DeviceContext* diagnostics=nullptr;
};


class SolidThermalIterationGraph {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    SolidThermalIterationGraph(SolidThermalProperties&,ImplicitDiffusion&,SparseConjugateGradient&,const SolidThermalResidentProblem&);
    ~SolidThermalIterationGraph();
    void enqueue(void* producerStream);
    void awaitCompletion()const;
    void acceptExternalCompletion(const std::shared_future<void>& completion);
    void resetContinuation(void* stream);
    const int* continuationStage() const;
    const int* capacityPendingDevice() const;
    bool servicePendingCapacity();
    ExecutionGraphNode appendTo(ExecutionGraph,ExecutionGraphNode dependency=nullptr,bool contactCandidate=false);
    void prepareContactWindow(const std::vector<int>& cells);
    void enqueueContactWindowStart(void* executionStream);
    void enqueueContactState(void* executionStream);
    ThermalSolidContactDeviceView contactState() const;
    void acceptExternalExecution(void* producerStream);
    diagnostics::DeviceContext* diagnosticsContext() const;




    const SolidThermalIteration* deviceReport()const;
    void* producerStream()const;
    SolidThermalIteration collect(diagnostics::DeviceContext* diagnosticOutput=nullptr);
};
struct SolidContactConvergence {GpuReal temperatureChange=0,energyDifference=0,energyScale=1;};
class SolidThermalContact {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    SolidThermalContact();~SolidThermalContact();
    void begin(const std::vector<int>& primaryForAuxiliary,const std::vector<double>& primaryDelta,
        const std::vector<double>& auxiliaryDelta,const std::vector<double>& auxiliaryArea);
    void evaluate(const ThermalSolidContactDeviceView& primary,const ThermalSolidContactDeviceView& auxiliary,double interval,
        ThermalInterfaceEnergyDeviceView& primaryEnergy,ThermalInterfaceEnergyDeviceView& auxiliaryEnergy,
        std::vector<double>& primaryAudit,std::vector<double>& auxiliaryAudit);
    SolidContactConvergence convergence(const ThermalSolidContactDeviceView& primary,const ThermalSolidContactDeviceView& auxiliary);
    ThermalInterfaceEnergyDeviceView primaryEnergy(const double* interval=nullptr) const;
    ThermalInterfaceEnergyDeviceView auxiliaryEnergy(const double* interval=nullptr) const;
    void enqueueWindowStart(void* executionStream);
    void enqueueEvaluate(const ThermalSolidContactDeviceView&,const ThermalSolidContactDeviceView&,
        double interval,const double* deviceInterval,void* executionStream);
    const SolidContactConvergence* enqueueConvergence(const ThermalSolidContactDeviceView&,
        const ThermalSolidContactDeviceView&,void* executionStream);
};
struct SolidContactIterationControls {
    int maximumIterations=1;GpuReal temperatureTolerance=0,energyTolerance=0;
};
struct SolidContactIteration {
    int iteration=0;bool valid=true,converged=false;SolidContactConvergence convergence;
};
class SolidContactIterationGraph {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    SolidContactIterationGraph(SolidThermalIterationGraph& primary,SolidThermalIterationGraph& auxiliary,
        SolidThermalContact&,const SolidContactIterationControls&,double interval,const double* deviceInterval);
    ~SolidContactIterationGraph();


    ExecutionGraphNode appendTo(ExecutionGraph,ExecutionGraphNode dependency=nullptr);
    void resetContinuation(void* stream);
    const int* continuationStage()const;
    bool servicePendingCapacity();
    void acceptExternalCompletion(const std::shared_future<void>&);
    void acceptExternalExecution(void* producerStream);
    const SolidContactIteration* deviceReport()const;
    void* producerStream()const;
    void awaitCompletion()const;
    void enqueue(void* producerStream);
    SolidContactIteration collect();
};
}}
#endif

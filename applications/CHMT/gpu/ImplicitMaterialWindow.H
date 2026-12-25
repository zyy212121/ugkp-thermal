#pragma once
#include "core/WallHeatIntegral.H"
#include "core/Types.H"
#include "core/ConstitutiveLaw.H"
#include "materials/GasShearErosion.H"
#include "../../../common/GpuPrecisionTypes.H"
#include "../../../common/gpu/ExecutionGraph.H"
#include <string>
#include <vector>

namespace ugkp::diagnostics {struct DeviceContext;}
namespace ugkp::gpu {class ImplicitDiffusion;class SparseConjugateGradient;}
namespace chmt {
struct MaterialBackend;
struct HostState;
struct HostMesh;
struct CouplingInterval;
struct CpuMaterialControls;
struct CoupledSurfaceDownload;
struct ResidentMaterialDriveHistory;
struct GasWindowProgress;
struct IntervalRadiationDeviceView;
struct ImplicitWindowRemoval {Real target=0;bool removed=false;};
struct ImplicitWindowReport {
    MechanicalRemoval shear{},impact{};
    Real strippedMass=0;
    std::uint64_t frames=0;
    int iterations=0,linearSolves=0,linearIterations=0;
    bool initialized=false,linearPrepared=false,requiresLinearSolve=false,complete=false,converged=false,capacity=false;
    PhysicalReal massResidual=0,temperatureResidual=0;
    EnergyReal energyResidual=0,boundaryEnergy=0,cellEnergyResidual=0;
};
struct ImplicitWindowThermalFields {
    GpuReal* capacity=nullptr;
    GpuReal* source=nullptr;
    GpuReal* conductivity=nullptr;
    void* stream=nullptr;
};

bool beginImplicitMaterialExchange(MaterialBackend&,const HostState&,const CouplingInterval&,
    const CpuMaterialControls&,std::string&);
ugkp::gpu::ExecutionGraphNode appendImplicitMaterialExchange(MaterialBackend&,const ResidentMaterialDriveHistory&,
    const GasWindowProgress*,bool,ugkp::gpu::ExecutionGraph,ugkp::gpu::ExecutionGraphNode,void*,WallHeatIntegral*);
void enqueueImplicitMaterialFrame(MaterialBackend&,const CoupledSurfaceDownload*,std::size_t faces,
    std::uint64_t acceptedFrame,bool particles,void* stream,WallHeatIntegral* heat);
bool collectImplicitWindowRemoval(MaterialBackend&,std::vector<ImplicitWindowRemoval>&,std::string&);
bool implicitWindowMeshConfigured(const MaterialBackend&,const HostMesh&,const std::vector<Real>&);
bool configureImplicitWindowMesh(MaterialBackend&,const HostMesh&,const std::vector<Real>&,
    const std::vector<Real>& nativeVolumes,const std::vector<int>& conductionFaces,std::string&);
ImplicitWindowThermalFields implicitWindowThermalFields(MaterialBackend&);
bool configureImplicitWindowConduction(MaterialBackend&,ugkp::gpu::ImplicitDiffusion&,
    ugkp::gpu::SparseConjugateGradient&,std::string&);
unsigned long long implicitWindowRevision(const MaterialBackend&);
const ugkp::diagnostics::DeviceContext* implicitWindowDiagnostics(const MaterialBackend&);
void orderImplicitWindow(MaterialBackend&,void* destination);
void acceptImplicitWindowExecution(MaterialBackend&,void* producer);
ugkp::gpu::ExecutionGraphNode appendImplicitMaterialSolve(MaterialBackend&,const EnergyReal* radiation,
    ugkp::gpu::ExecutionGraph,ugkp::gpu::ExecutionGraphNode,void*);
bool runImplicitMaterialSolve(MaterialBackend&,const IntervalRadiationDeviceView&,std::string&);
bool completeImplicitMaterialSolve(MaterialBackend&,ImplicitWindowReport&,std::string&);
bool collectImplicitInventory(MaterialBackend&,std::vector<SolidQ>&,std::string&);
bool snapshotConstitutive(MaterialBackend&,const HostState&,std::vector<MaterialFields>&,
    std::vector<MaterialInventoryCarry>*,std::string&);
bool snapshotMaterialInventoryCarry(MaterialBackend&,std::vector<MaterialInventoryCarry>&,std::string&);
bool commitImplicitMaterialInventory(MaterialBackend&,const std::vector<SolidQ>&,std::string&);
}

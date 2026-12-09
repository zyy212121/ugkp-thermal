#ifndef UGKP_GPU_INTERFACE_GAS_STAGE_H
#define UGKP_GPU_INTERFACE_GAS_STAGE_H
#include "InterfaceGasPointMotion.H"
#include "LocalFrameStageGeometry.H"
#include "ResidentStageGeometry.H"
#include "../Diagnostics.H"
namespace ugkp { namespace gpu { namespace geometry {
struct InterfaceGasStageDefinition {
    InterfaceGasPointMotionDefinition motion;
    std::vector<int> wallFaces,periodicPartner;
};
struct InterfaceGasStageInput {
    InterfaceGasPointMotionInput motion;
    StageGeometryControls controls;
};
struct InterfaceGasStageView {
    InterfaceGasPointMotionView motion;
    StageGeometryDeviceView geometry;
    const ugkp::diagnostics::DeviceContext* diagnostics=nullptr;
};
struct InterfaceGasStageResult {
    InterfaceGasPointMotionResult motion;
    StageGeometryStatus status;
    ugkp::diagnostics::DeviceContext diagnostics{};
    RebuildResult endpoint;
    std::vector<double> oldVolume,sweep;
    std::vector<Point> velocity;
};



class InterfaceGasStage {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    InterfaceGasStageResult collect();
    ExecutionGraphNode appendBorrowed(ExecutionGraph,ExecutionGraphNode,LocalFrameStageView,StageGeometryControls);
    explicit InterfaceGasStage(const InterfaceGasStageDefinition&);
    ~InterfaceGasStage();
    InterfaceGasStageView view()const;
    ExecutionGraphNode appendTo(ExecutionGraph,ExecutionGraphNode,const InterfaceGasStageInput*);
    void prepare(const InterfaceGasStageInput*,void* stream=nullptr);
    InterfaceGasStageResult solveBorrowed(const Point* solidEndpoint,StageGeometryControls);
    InterfaceGasStageResult solve(const std::vector<Point>& solidEndpoint,StageGeometryControls);
};
}}}
#endif

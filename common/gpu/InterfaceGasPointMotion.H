#ifndef UGKP_GPU_INTERFACE_GAS_POINT_MOTION_H
#define UGKP_GPU_INTERFACE_GAS_POINT_MOTION_H
#include "PolyhedralGeometry.H"
#include "InterfacePointDisplacement.H"
#include "ExecutionGraph.H"
namespace ugkp { namespace gpu { namespace geometry {
enum class InterfaceGasMotionFailure:int {None,EmptyFreePoint,EmptyNormal,EmptyPair,NonfiniteFixed,IsolatedPoint,NoAnchor,Harmonic};
struct InterfaceGasMotionStatus {
    int changed=0,index=-1;
    InterfaceGasMotionFailure failure=InterfaceGasMotionFailure::None;
    HarmonicDeviceStatus harmonic;
    double harmonicTolerance=0;
};
struct InterfaceGasMeshDefinition {
    Topology topology;
    std::vector<int> offsets,neighbours;
    std::vector<Point> points;
    std::vector<unsigned char> fixed;
    std::vector<PointSlide> slide;
    // Optional multiplier per adjacency entry, used only for Dirichlet neighbours.
    std::vector<double> wallEdgeStiffness;
    double geometricTolerance=0;
    int harmonicMaximumIterations=20000;
};
struct InterfaceGasPointMotionDefinition {
    InterfaceGasMeshDefinition gas;
    Topology solidTopology;
    std::vector<Point> oldSolid;
    std::vector<int> solidFaces,solidToGas,emptyMate;
    int emptyAxis=-1;
};
struct InterfaceGasPointMotionInput {
    InterfacePointDisplacementInput interface;
    double geometricTolerance=0;
};
struct InterfaceGasPointMotionView {
    const Point* points=nullptr;
    const InterfaceGasMotionStatus* status=nullptr;
};
struct InterfaceGasPointMotionResult {std::vector<Point> points;InterfaceGasMotionStatus status;};




class InterfaceGasPointMotion {
    friend class InterfaceGasStage;
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    explicit InterfaceGasPointMotion(const InterfaceGasPointMotionDefinition&);
    ~InterfaceGasPointMotion();
    InterfaceGasPointMotionView view()const;
    ExecutionGraphNode appendTo(ExecutionGraph,ExecutionGraphNode,const InterfaceGasPointMotionInput*);
    void solveDevice(const InterfaceGasPointMotionInput*,void* stream=nullptr);
    InterfaceGasPointMotionResult solve(const std::vector<Point>& solidEndpoint);
};
}}}
#endif

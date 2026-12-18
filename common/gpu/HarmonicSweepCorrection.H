#ifndef UGKP_GPU_HARMONIC_SWEEP_CORRECTION_H
#define UGKP_GPU_HARMONIC_SWEEP_CORRECTION_H
#include "PolyhedralGeometry.H"
#include "ExecutionGraph.H"
#include "SweepPlanarity.H"
namespace ugkp { namespace gpu { namespace geometry {
struct HarmonicBoundaryMode {
    int point=-1,partner=-1;
    Point displacement{};
};
struct HarmonicSweepDefinition {
    Topology topology;
    std::vector<Point> points;
    std::vector<int> offsets,neighbours,faces;
    std::vector<unsigned char> fixed;
    std::vector<PointSlide> slide;
    std::vector<double> scales;
    std::vector<PlanarConstraint> planar;
    std::vector<HarmonicBoundaryMode> modes;
    // The residual owner lends its target array for this geometry solve.
    std::vector<std::vector<int>> recessionGroups;
    double* adjustedTargets=nullptr;
    double harmonicTolerance=0;
    int harmonicMaximumIterations=20000;
};
struct HarmonicSweepDeviceProblem {
    const Point* old=nullptr;
    const Point* endpoint=nullptr;
    const double* scales=nullptr;
    const PlanarConstraint* planar=nullptr;
    const HarmonicBoundaryMode* modes=nullptr;
    const double* rhs=nullptr;
    int columns=0;
    double harmonicTolerance=0,rankTolerance=0,consistencyTolerance=0;
    int planarCount=-1;
};
struct HarmonicSweepStatus {
    int error=0,mode=0,modeSolves=0,rank=0;
    int failedMode=-1,errorPoint=-1,linearInitialized=0,linearValid=0;
    int rows=0;

};
struct HarmonicSweepDeviceView {
    const Point* correction=nullptr;
    const HarmonicSweepStatus* status=nullptr;
    const HarmonicDeviceStatus* modes=nullptr;
    MinimumNormDeviceView linear{};
};
struct HarmonicSweepResult {
    std::vector<Point> correction;
    std::vector<double> rhs;
    std::vector<HarmonicDeviceStatus> modes;
    HarmonicSweepStatus status;
};




class HarmonicSweepCorrection {
    friend class SweepResidualEvaluation;
    struct Implementation;std::unique_ptr<Implementation> data_;
    ExecutionGraphNode appendFit(ExecutionGraph,ExecutionGraphNode,const HarmonicSweepDeviceProblem*,bool,const int*);
    ExecutionGraphNode appendNewtonStep(ExecutionGraph,ExecutionGraphNode,const Point*,const double*,
        const double*,double,SweepPlanarityView,const int*);
public:
    explicit HarmonicSweepCorrection(const HarmonicSweepDefinition&);
    HarmonicSweepCorrection(const HarmonicSweepDefinition&,int planarCapacity);
    ~HarmonicSweepCorrection();
    HarmonicSweepDeviceView view()const;
    ExecutionGraphNode appendTo(ExecutionGraph,ExecutionGraphNode,
        const HarmonicSweepDeviceProblem* deviceProblem,bool snapshotRequest=true);
    // A Newton step borrows the request captured before the enclosing loop.
    ExecutionGraphNode appendBorrowed(ExecutionGraph,ExecutionGraphNode,const Point*,const double* rhs,
        const double* consistency,double rankTolerance,SweepPlanarityView);
    void solveDevice(const HarmonicSweepDeviceProblem*,void* stream=nullptr);



    HarmonicSweepResult solveBorrowed(const Point* endpoint,const double* rhs,
        const double* consistencyTolerance,double rankTolerance,
        SweepPlanarityView layout={},bool publishCorrection=true);
    HarmonicSweepResult solve(const std::vector<Point>& endpoint,const std::vector<double>& rhs,
        double rankTolerance,double consistencyTolerance);
};
}}}
#endif

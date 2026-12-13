#ifndef UGKP_GPU_SWEEP_RESIDUAL_H
#define UGKP_GPU_SWEEP_RESIDUAL_H
#include "PolyhedralGeometry.H"
#include "SweepResidualMath.H"
#include "SweepPlanarity.H"
#include "SweepTrial.H"
#include "ResidentStageGeometry.H"
#include "../Diagnostics.H"
namespace ugkp { namespace gpu { namespace geometry {
enum class SweepResidualFailure:int {None,Endpoint,EmptyNormal,EmptyTangential,Sweep,FaceResidual,PlanarResidual,Metric,Layout};
struct SweepResidualStatus {
    double metric=0,maximumSweep=0,maximumPlanarity=0,consistencyTolerance=0;
    SweepResidualFailure failure=SweepResidualFailure::None;
    int index=-1,rows=0;
};
class HarmonicSweepCorrection;
class LocalFrameStageGeometry;
class InterfaceGasStage;
struct SweepNewtonReport {
    SweepResidualStatus retained{};
    diagnostics::Record fatal{};
    int iterations=0,modeSolves=0,lineSearchTrials=0,rank=0,correctionError=0,index=-1,rankRow=-1;
    unsigned long long modeWarnings=0,rankWarnings=0;
    double modeResidual=0,rankResidual=0,rankTolerance=0;
    bool certificateCurrent=false;
};
struct SweepResidualProblem {
    const Point* old=nullptr;const Point* endpoint=nullptr;
    const double *targets=nullptr,*scales=nullptr,*faceCeiling=nullptr,*planeTolerance=nullptr;
    const PlanarConstraint* planar=nullptr;
    double absoluteTolerance=0,relativeTolerance=0,rankTolerance=0;
    int planarCount=-1;
};
struct SweepResidualView {
    const SweepResult* sweptFaces=nullptr;
    const double* residual=nullptr;
    const double* rhs=nullptr;
    const SweepResidualStatus* status=nullptr;
};


class ResidentSweepResidual {
    friend class SweepResidualEvaluation;
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    ResidentSweepResidual(const Topology&,int points,const std::vector<int>& faces,
        int planes,int emptyAxis=-1,const std::vector<int>& emptyMate={});
    ~ResidentSweepResidual();
    SweepResidualView view()const;
    void evaluate(const SweepResidualProblem*,void* stream=nullptr);
};
struct SweepResidualDefinition {
    Topology topology;std::vector<Point> old;
    std::vector<int> faces,emptyMate;
    std::vector<double> targets,scales,faceCeiling,planeTolerance;
    std::vector<PlanarConstraint> planar;
    double absoluteTolerance=0,relativeTolerance=0,rankTolerance=0;
    int emptyAxis=-1;
};
struct SweepTrialEvaluation {
    SweepTrialStatus coordinate;
    SweepResidualStatus residual;
    bool sufficientDecrease=false;
};
struct SweepLineSearchStatus {
    SweepTrialEvaluation trial;
    int nextBacktrack=0,trials=0;
    bool candidate=false,evaluated=false,exhausted=false;
};


class SweepResidualEvaluation {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    explicit SweepResidualEvaluation(const SweepResidualDefinition&);
    SweepResidualEvaluation(const SweepResidualDefinition&,double coordinateUncertainty);
    ~SweepResidualEvaluation();
    SweepResidualView view()const;
    const Point* endpoint()const;
    SweepPlanarityView planarity()const;
    int planeCapacity()const;
    double* adjustableTargets()const;
    SweepResidualStatus evaluate(const std::vector<Point>&);
    SweepResidualStatus evaluateHarmonic(HarmonicPointMotion&,const std::vector<Point>& boundary,HarmonicDeviceStatus&);
    // Reparameterize a retained normal-motion trajectory before certification.
    bool balanceVolume(int faceCount,const std::vector<double>& target,const std::vector<int>& pointBody);


    SweepNewtonReport refine(HarmonicSweepCorrection&,LocalFrameStageGeometry&,InterfaceGasStage*,
        StageGeometryControls,double rankTolerance,double harmonicTolerance,int maximumIterations,int maximumTrials,std::vector<double>* projected=nullptr);
    void beginLineSearch();
    SweepLineSearchStatus lineSearch(const Point* correction,int maximumTrials,bool restart);
    std::vector<Point> publishEndpoint();
};
}}}
#endif

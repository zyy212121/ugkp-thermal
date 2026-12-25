#ifndef CHMT_CORE_HOSTSTATE_H
#define CHMT_CORE_HOSTSTATE_H
#include "Configuration.H"
#include "ParticleSamplingHistory.H"
#include "../../../common/SharedSnapshotVector.H"
#include <vector>
#include <array>
#include <memory>
namespace chmt {
struct HostMesh {
    std::shared_ptr<const ugkp::boundary::Definition> gasBoundary;
    std::vector<Vec3> referencePoints{};
    std::vector<Vec3> points{},oldPoints{},cellCentres{},faceCentres{},areaVectors{},meshVelocity{};
    std::vector<Real> volumes{},oldVolumes{},wallDistance{};
    std::vector<int> faceOffsets{},facePoints{},owner{},neighbour{},periodicPartner{},cellFaceOffsets{},cellFaces{},cellFaceSigns{};
    std::vector<BoundaryKind> boundaryKind{};std::vector<GasPrimitive> boundaryPrimitive{};std::vector<int> boundaryPatch{};

    std::vector<ThermalBoundaryKind> thermalBoundary{};
    std::vector<std::array<unsigned char,2>> sstPatchModes{};
    std::vector<SstPrimitive> boundarySst{};std::vector<std::uint64_t> faceIds{};
    std::uint64_t geometryVersion=0,topologyHash=0;
};
struct SurfaceMesh {
    std::vector<unsigned char> ablating{};
    std::vector<PhysicalVec3> prescribedTopTraction{},prescribedPressureGradient{};
    std::vector<Vec3> edgeOwnerOffset{},edgeNeighbourOffset{};
    std::vector<Real> gasDistance{},solidDistance{};
    std::vector<int> wallTreatment; // derived from the current gas patch selection
    std::vector<int> gasFace{},solidFace{},solidCell{},edgeOwner{},edgeNeighbour{};
    std::vector<std::uint64_t> persistentId{};
    std::vector<Real> edgeLength{},area{},oldArea{},sweptEdgeArea{};
    std::vector<Vec3> edgeConormal{},centre{},normal{},meshVelocity{};
    std::vector<PhysicalVec3> baseVelocity{};

    std::vector<int> gasMapOffsets{},gasMapFaces{};std::vector<Real> gasMapWeights{};

    std::vector<int> normalOffsets{};std::vector<Real> normalCoordinates{},normalLayerVolume{},oldNormalLayerVolume{};
    std::vector<PhysicalReal> normalLayerMass{};
    std::vector<Real> normalThickness{};
    std::vector<PhysicalReal> normalPressure{},normalPressureRate{};
    std::vector<EnergyReal> bottomTemperature{},topTemperature{},bottomHeatFlux{},topHeatFlux{};
};
struct HostStageGeometry {
    Real interval=0;
    std::uint64_t geometryVersion=0,topologyHash=0;
    std::vector<Real> oldVolume{},newVolume{},evaluationVolume{},sweptVolume{};
    std::vector<Vec3> areaVector{},cellCentre{},faceCentre{},oldPoints{},newPoints{};
};

struct GasSstIntegralAudit {
    EnergyReal transportK=0,sourceK=0,constraintK=0;
    PhysicalReal transportOmega=0,sourceOmega=0,constraintOmega=0;
};

struct HostFieldState {
    Real nextDt=0,lastAcceptedDt=0;
    int stepsSinceCourant=-1;
    Real radiationTime=0;
    std::vector<int> particleSourceFaces;
    std::vector<PhysicalReal> particleSourceResidualMass;
    SurfaceMesh surface{};
    std::vector<ugkwp::ChemistryAudit<PhysicalReal,Ns>> gasChemistryAudit{};
    std::vector<GasQ> gas{};std::vector<SolidQ> solid{};
    std::vector<MaterialInventoryCarry> checkpointCarry{};
    std::vector<EnergyReal> gasTemperature{};
    std::vector<SurfaceFront> surfaceFront{};std::vector<SstQ> sst{};

    std::vector<Real> solidSweepRemainder{};
    std::vector<Real> thermalSweepRemainder{}; // independent carry in combined motion
    std::vector<PhysicalReal> gasVoidFraction{};
    std::vector<EnergyReal> normalEnthalpy{};
    std::vector<EnergyReal> normalAcceptedWallHeat{};

    GasSstIntegralAudit gasSstAudit{};
    Real time=0;std::uint64_t acceptedSteps=0,rejectedSteps=0,commitSequence=0;Budget budget{};
};
struct HostDynamicState : HostFieldState {
    ugkp::exchange::ParticleSamplingHistory particleSampling;
    std::vector<ParticleQ> particles{};
};
struct HostState : HostDynamicState {
    std::array<HostStageGeometry,2> gasStages{},solidStages{};
    HostMesh gasMesh{},solidMesh{};
};

inline Real gasPhaseVolume(const HostState& state,std::size_t cell) {
    return state.gasMesh.volumes[cell]*(state.gasVoidFraction.empty()?Real(1):Real(state.gasVoidFraction[cell]));
}
struct StepReport {
    Real acceptedDt=0,nextDt=0,couplingResidual=0,gclResidual=0,minimumVolume=0,minimumMass=0,minimumTemperature=0;
    int iterations=0,rejectedTrials=0;
    std::uint64_t commitSequence=0;Budget budget{};
};
}
#endif

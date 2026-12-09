#ifndef CHMT_ABLATION_CPUSURFACEINTERFACE_H
#define CHMT_ABLATION_CPUSURFACEINTERFACE_H
#include "core/HostState.H"
#include "coupling/IntervalContracts.H"
#include "ablation/InterfaceMath.H"
namespace chmt {
struct CpuSurfaceResult {
    std::vector<SurfacePhysicsResult> physics;
    std::vector<ExchangePacket> phasePackets;
    std::vector<WallFaceSample> wall;
};




}
#endif

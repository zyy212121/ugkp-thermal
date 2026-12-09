#pragma once
#include "SolidThermalMath.H"

namespace ugkp::gpu {

// Non-owning view of the finite-volume solid underlying the particle-contact faces.
// Rows belonging to the same solid cell share its single enthalpy inventory.
struct ParticleSolidContactPort {
    const NativeCaloricTable* tables=nullptr;
    const GpuReal* knots=nullptr;
    int knotCount=0;
    const int* boundaryFaces=nullptr;
    int groups=0;
    const int* groupOffsets=nullptr;
    const int* groupRows=nullptr;
    const int* owners=nullptr;
    const GpuReal* cellTemperature=nullptr;
    const GpuReal* cellRemainder=nullptr;
    const GpuReal* volume=nullptr;
    const GpuReal* area=nullptr;
    const GpuReal* delta=nullptr;
    int maximumIterations=0;
    GpuReal temperatureTolerance=0,absoluteEnergyTolerance=0,relativeEnergyTolerance=0;
    // False selects the explicit interface advance: each substep publishes the
    // parcels at the enthalpy-consistent owner temperature and never solves the
    // face energy balance. One sweep instead of the Picard set, at the price of
    // stability resting on the coupling window alone.
    bool contactPicard=false;
};

struct ContactParcelLink {
    int next;
    GpuReal incidentTemperature;
};
struct ContactFaceSeed {
    CompensatedValue<GpuReal> wall;
    GpuReal inverseSlope;
};
struct ContactParcelStage {
    int parcel;
    int rank;
};
struct ParticleSolidContactWorkspace {
    ParticleSolidContactPort port;
    int* rowForFace=nullptr;
    int* heads=nullptr;
    ContactFaceSeed* seeds=nullptr;
    ContactParcelLink* links=nullptr;
    int faceCapacity=0,rowCapacity=0,seedCapacity=0,parcelCapacity=0;
    int directoryLevel=0;
    int rows=0;
    int* rowCount=nullptr;
    int* rowOffset=nullptr;
    int* stagedCount=nullptr;
    ContactParcelStage* staged=nullptr;
    int* parcelIndex=nullptr;
    GpuReal* publishCache=nullptr;
    int publishCacheSlots=0;
    int rowCountCapacity=0,rowOffsetCapacity=0,stagedCountCapacity=0,
        stagedCapacity=0,parcelIndexCapacity=0,publishCacheCapacity=0;
    GpuReal* explicitWall=nullptr;
    int* explicitRowState=nullptr;
    int explicitWallCapacity=0,explicitRowStateCapacity=0;
    int explicitFlat=0;
    int explicitStages=0;
};

}

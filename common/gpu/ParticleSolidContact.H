#pragma once
#include "SolidThermalMath.H"
#include "../wall/ParticleContactBudget.H"

namespace ugkp::gpu {

// Non-owning view of the finite-volume solid underlying the particle-contact faces.
// Rows belonging to the same solid cell share its single enthalpy inventory.
struct ParticleSolidContactPort {
    const NativeCaloricTable* tables=nullptr;
    const GpuReal* knots=nullptr;
    int knotCount=0;
    const int* boundaryFaces=nullptr;
    const ThermalPropertyResult* interfaceProperties=nullptr;
    int groups=0;
    const int* groupOffsets=nullptr;
    const int* groupRows=nullptr;
    const int* owners=nullptr;
    const GpuReal* cellTemperature=nullptr;
    const GpuReal* cellRemainder=nullptr;
    const GpuReal* volume=nullptr;
    const GpuReal* area=nullptr;
    const GpuReal* valueDelta=nullptr;
    ugkp::contact::LensMaterial lensMaterial;
    int maxRowsPerOwner=1;
    int maximumIterations=0;
    GpuReal temperatureTolerance=0,absoluteEnergyTolerance=0,relativeEnergyTolerance=0;
};

struct ContactParcelLink {
    int next;
    int face;
    GpuReal gap;
};
struct ContactParcelStage {
    int parcel;
    int rank;
};
struct ParticleSolidContactWorkspace {
    ParticleSolidContactPort port;
    int* rowForFace=nullptr;
    int* heads=nullptr;
    ContactParcelLink* links=nullptr;
    int faceCapacity=0,rowCapacity=0,parcelCapacity=0;
    int directoryLevel=0;
    int rows=0;
    int* rowCount=nullptr;
    int* rowOffset=nullptr;
    int stagedCount=0,directLensCount=0,coldCount=0;
    ContactParcelStage* staged=nullptr;
    int* parcelIndex=nullptr;
    int rowCountCapacity=0,rowOffsetCapacity=0,
        stagedCapacity=0,parcelIndexCapacity=0;
    GpuReal* explicitWall=nullptr;
    int* explicitRowState=nullptr;
    int explicitWallCapacity=0,explicitRowStateCapacity=0;
    int explicitFlat=0;
    int explicitStages=0;
};

}

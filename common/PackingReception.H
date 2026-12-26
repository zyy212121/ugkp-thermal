#pragma once
#include "ParticleInteriorBounds.H"

namespace ugkp
{
struct PackingBedCell
{
    double mobile, fixed, incoming;
    double incidentMass, fluctuationEnergy;
    double momentum[3], impulse[3];
    double predictor[3], trial[3], trialNorm, trialWork;
    int leader, opposingWave;
};

struct PackingSelection
{
    unsigned long long above,chosen,threshold;
    double held;
    int count,receiver;
    bool done;
};

struct PackingReception
{
    static constexpr int selectBits=8;
    static constexpr int selectBins=1<<selectBits;
    int resolveGrid=0,largestReceiver=0;
    int maxThreadsPerMultiprocessor=0;
    PackingSelection selection{};
    double* mass = nullptr;
    particleTracking::InteriorBounds* donorStorage = nullptr;
    particleTracking::InteriorBounds* donorBounds = nullptr;
    int* arrivals = nullptr;
    int* bucketEnd = nullptr;
    int* next = nullptr;
    int* queue = nullptr;
    int* crossings = nullptr;
    int* bucket = nullptr;
    unsigned long long* credit = nullptr;
    PackingBedCell* bed = nullptr;
    double* bedRemaining = nullptr;
    double* bedWallImpulse = nullptr;
    int* bedActive = nullptr;
    int bedGrid[2]={};
    int bedWave=0,bedSweep=0;
    int massMismatch = 0;
    bool injectionMassOnly = false;
    bool massPatternChecked = false;
    int massGridLow = 2048;
    int massGridHigh = -2048;
    bool freeFlightsReady = false;
    bool exactFlightMassReady = false;
    int flightInventoryRequired = 0;
    bool deferInteriorFlight = false;
    int pendingTracking = -1;
    static constexpr int advancedInside = -5;
    static constexpr int denied = -2;
    static constexpr int retrace = -3;
    // The full free-flight endpoint passed its donor's planes on the first segment.
    static constexpr int insideDonor = -4;
};
}

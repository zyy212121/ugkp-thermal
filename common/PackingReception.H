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
};

struct PackingReception
{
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
    int massGridLow = 2048;
    int massGridHigh = -2048;
    bool freeFlightsReady = false;
    bool exactFlightMassReady = false;
    static constexpr int denied = -2;
    static constexpr int retrace = -3;
    // The full free-flight endpoint passed its donor's planes on the first segment.
    static constexpr int insideDonor = -4;
};
}

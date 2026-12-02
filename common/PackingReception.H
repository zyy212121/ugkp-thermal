#pragma once

namespace ugkp
{
struct PackingReception
{
    double* mass = nullptr;
    int* head = nullptr;
    int* next = nullptr;
    int* queue = nullptr;
    int massGridLow = 2048;
    int massGridHigh = -2048;
    bool freeFlightsReady = false;
    static constexpr int denied = -2;
    static constexpr int retrace = -3;
    // The full free-flight endpoint passed its donor's planes on the first segment.
    static constexpr int insideDonor = -4;
};
}

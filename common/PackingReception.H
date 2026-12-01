#pragma once

namespace ugkp
{
struct PackingReception
{
    double* mass = nullptr;
    int* head = nullptr;
    int* next = nullptr;
    int* queue = nullptr;
    bool freeFlightsReady = false;
    static constexpr int denied = -2;
    static constexpr int retrace = -3;
};
}

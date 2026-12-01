#pragma once

namespace ugkp
{
struct PackingReception
{
    double* mass = nullptr;
    int* head = nullptr;
    int* next = nullptr;
    int* queue = nullptr;
    static constexpr int denied = -2;
};
}

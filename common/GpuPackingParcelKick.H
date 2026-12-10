#pragma once

template<class Real>
struct PackingParcelKick
{
    int particle;
    Real dx, dy, dz;
};

template<class Real>
struct PackingFaceWork
{
    int face, taskBegin, taskCount, flags;
    Real budget, lower, upper;
};

constexpr int packingSectionBits = 4;
constexpr int packingSectionNodes = (1 << packingSectionBits) - 1;

#pragma once

namespace ugkp
{
namespace exchange
{
enum Drag { none = 0, schillerNaumann = 1, gidaspow = 2 };
template<class Word>
inline int dragModelId(const Word& name)
{
    return name=="none" ? none : name=="SchillerNaumann" ? schillerNaumann
         : name=="GidaspowErgunWenYu" ? gidaspow : -1;
}

template<class Real>
struct alignas(4*sizeof(Real)) PrimitiveSnapshot
{
    Real temperature, ux, uy, uz;
};

template<class Real>
struct alignas(4*sizeof(Real)) TransportSnapshot
{
    Real density, viscosity, conductivity, prandtlOneThird;
};

struct Dynamics
{
    bool wallProfile = false;
    bool wallDrag = true;
    bool dispersion = false;
    bool lift = false;
    double dispersionTimeScale = 0.15;

    bool active() const { return wallProfile || dispersion || lift; }
    const char* wallName() const { return wallProfile ? "wallProfile" : "cellMean"; }
    const char* dispersionName() const { return dispersion ? "eddyInteraction" : "none"; }
    const char* liftName() const { return lift ? "saffmanMei" : "none"; }
};

struct Kernels
{
    const void* accumulate = nullptr;
    const void* advance = nullptr;
};
inline constexpr int stride = 10;
}
}

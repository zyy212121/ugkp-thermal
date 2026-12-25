#ifndef CHMT_CORE_TYPES_H
#define CHMT_CORE_TYPES_H

#include <cmath>
#include "../../../common/GpuPrecisionTypes.H"
#include "../../../common/gasBoundary/Definition.H"
#include "../../../common/thermal/ParticleState.H"
#include <cstdint>
#include <limits>
#include <type_traits>
#include "../../../common/gasTransport/GasModel.H"

#include "../../../common/gasTransport/GasBuildConfig.H"

#ifdef __CUDACC__
#define CHMT_HD __host__ __device__
#else
#define CHMT_HD
#endif

namespace chmt {
using Real = double;
using EnergyReal = GpuEnergy;
using PhysicalReal = GpuReal;
constexpr int Ns=ugkwp::compiledGasSpecies, Nc=2, Nr=8, Ne=8;
constexpr PhysicalReal universalGasConstant=PhysicalReal(8.31446261815324);


constexpr std::uint64_t defaultSpeciesNameHash() {
    std::uint64_t h=14695981039346656037ULL;
    for(int s=0;s<Ns;++s){
        h^=static_cast<unsigned char>('S');h*=1099511628211ULL;
        int divisor=1;while(s/divisor>=10)divisor*=10;
        for(;divisor;divisor/=10){h^=static_cast<unsigned char>('0'+(s/divisor)%10);h*=1099511628211ULL;}
        h*=1099511628211ULL;
    }
    return h;
}
constexpr std::uint64_t defaultSpeciesHash=defaultSpeciesNameHash();

template<class T> CHMT_HD inline bool finite(T x){return std::isfinite(x);}
template<class T> CHMT_HD inline T absValue(T x){return x<T(0)?-x:x;}
template<class A,class B> CHMT_HD inline std::common_type_t<A,B> minValue(A a,B b){return a<b?a:b;}
template<class A,class B> CHMT_HD inline std::common_type_t<A,B> maxValue(A a,B b){return a>b?a:b;}
template<class T=PhysicalReal> CHMT_HD inline T undefinedValue(){return std::numeric_limits<T>::quiet_NaN();}

template<class T> struct Vector3 {
    using Scalar=T;
    T x=0,y=0,z=0;
};
using Vec3=Vector3<Real>;
using PhysicalVec3=Vector3<PhysicalReal>;

CHMT_HD inline PhysicalVec3 toPhysical(Vec3 v){return {PhysicalReal(v.x),PhysicalReal(v.y),PhysicalReal(v.z)};}
CHMT_HD inline Vec3 toGeometry(PhysicalVec3 v){return {Real(v.x),Real(v.y),Real(v.z)};}

template<class T> CHMT_HD inline Vector3<T> operator+(Vector3<T> a,Vector3<T> b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
template<class T> CHMT_HD inline Vector3<T> operator-(Vector3<T> a,Vector3<T> b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
template<class T> CHMT_HD inline Vector3<T> operator-(Vector3<T> a){return {-a.x,-a.y,-a.z};}
template<class T> CHMT_HD inline Vector3<T> operator*(Vector3<T> a,typename Vector3<T>::Scalar b){return {a.x*b,a.y*b,a.z*b};}
template<class T> CHMT_HD inline Vector3<T> operator*(typename Vector3<T>::Scalar b,Vector3<T> a){return a*b;}
template<class T> CHMT_HD inline Vector3<T> operator/(Vector3<T> a,typename Vector3<T>::Scalar b){
    if constexpr(std::is_same_v<T,Real>)return a*(T(1)/b);
    return {a.x/b,a.y/b,a.z/b};
}
template<class T> CHMT_HD inline Vector3<T>& operator+=(Vector3<T>& a,Vector3<T> b){a=a+b;return a;}
template<class T> CHMT_HD inline Vector3<T>& operator-=(Vector3<T>& a,Vector3<T> b){a=a-b;return a;}
template<class T> CHMT_HD inline Vector3<T>& operator*=(Vector3<T>& a,typename Vector3<T>::Scalar b){a=a*b;return a;}
template<class T> CHMT_HD inline Vector3<T>& operator/=(Vector3<T>& a,typename Vector3<T>::Scalar b){a=a/b;return a;}
template<class T> CHMT_HD inline T dot(Vector3<T> a,Vector3<T> b){return a.x*b.x+a.y*b.y+a.z*b.z;}
template<class T> CHMT_HD inline Vector3<T> cross(Vector3<T> a,Vector3<T> b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
template<class T> CHMT_HD inline T mag(Vector3<T> a){return std::sqrt(dot(a,a));}
template<class T> CHMT_HD inline bool finite(Vector3<T> a){return finite(a.x)&&finite(a.y)&&finite(a.z);}
template<class T> CHMT_HD inline Vector3<T> normalized(Vector3<T> a){
    const T m=mag(a);return m>0&&finite(m)?a/m:Vector3<T>{};
}

struct GasQ {
    PhysicalReal mass=0; PhysicalVec3 momentum{}; EnergyReal energy=0; PhysicalReal species[Ns]{};


};
CHMT_HD inline GasQ operator+(const GasQ& a,const GasQ& b) {
    GasQ q{};q.mass=a.mass+b.mass;q.momentum=a.momentum+b.momentum;q.energy=a.energy+b.energy;
    for(int s=0;s<Ns;++s)q.species[s]=a.species[s]+b.species[s];
    return q;
}
CHMT_HD inline GasQ operator-(const GasQ& a,const GasQ& b) {
    GasQ q{};q.mass=a.mass-b.mass;q.momentum=a.momentum-b.momentum;q.energy=a.energy-b.energy;
    for(int s=0;s<Ns;++s)q.species[s]=a.species[s]-b.species[s];
    return q;
}
CHMT_HD inline GasQ operator*(const GasQ& a,PhysicalReal b) {
    GasQ q{};q.mass=a.mass*b;q.momentum=a.momentum*b;q.energy=a.energy*EnergyReal(b);
    for(int s=0;s<Ns;++s)q.species[s]=a.species[s]*b;
    return q;
}
CHMT_HD inline GasQ operator*(PhysicalReal b,const GasQ& a) { return a*b; }
CHMT_HD inline GasQ& operator+=(GasQ& a,const GasQ& b) { a=a+b;return a; }
struct GasPrimitive { PhysicalReal rho=0;PhysicalVec3 velocity{};EnergyReal temperature=0,pressure=0,soundSpeed=0;PhysicalReal Y[Ns]{}; };
struct GasGradient { PhysicalVec3 rho{},velocity[3]{},temperature{},pressure{},Y[Ns]{}; };
struct MaterialInventoryCarry { PhysicalReal low[Nc]{}; EnergyReal energy=0; };
#include "MaterialStateLayout.inc"
using ParticleQ=ugkp::thermal::ParticleState<Vec3,PhysicalVec3>;

struct SstQ { EnergyReal rhoK=0; PhysicalReal rhoOmega=0; };
struct SstPrimitive {
    PhysicalReal k=0,omega=0,eddyViscosity=0,blend1=0,blend2=0;


};
struct SpeciesThermo {

    PhysicalReal R=0,cp0=0,cp1=0,e0=0,Tmin=0,Tmax=0,element[Ne]{};
    ugkwp::SpeciesThermoModel model=ugkwp::SpeciesThermoModel::LinearCp;
    PhysicalReal Tmid=0,nasa7[14]{};
    PhysicalReal referencePressure=101325,referenceTemperature=0,referenceEntropy=0;
    bool hasEntropyReference=false;
};
struct CondensedThermo { PhysicalReal rho=0,cp0=0,cp1=0,e0=0,conductivity=0,Tmin=0,Tmax=0,element[Ne]{}; };
struct Reaction {
    PhysicalReal A=0,temperaturePower=0,activationEnergy=0,condensedNu[Nc]{},gasNu[Ns]{},order[Nc]{};

};
using BoundaryKind = ugkp::boundary::Kind;
enum class ThermalBoundaryKind { ZeroGradient,FixedValue };
CHMT_HD inline bool fixedTemperature(const ThermalBoundaryKind* policy,int face) {
    return policy && policy[face]==ThermalBoundaryKind::FixedValue;
}
enum class ExchangeKind { GasSolid=0,PoreGas=3,ParticleGas=4,ParticleWall=5 };
enum class ReconstructionMode { LimitedLinear,SmoothVerification };
enum class ErrorLocation { None,Cell,Face,Reaction,Configuration,Layer,Particle };
enum class ErrorCode { Success=0,InvalidInput=1,Composition=2,PropertyRange=3,Inventory=4,Duplicate=5,Packet=6,Unsupported=7,Nonfinite=8 };
struct DeviceStatus { int code=0,index=-1;Real value=0;ErrorLocation location=ErrorLocation::None; };
CHMT_HD inline bool failStatus(DeviceStatus* out,ErrorCode code,int index,Real value,ErrorLocation location) {
    if(out){out->code=static_cast<int>(code);out->index=index;out->value=value;out->location=location;}return false;
}
constexpr unsigned ConsumeGas=1u,ConsumeSolid=2u,ConsumeParticle=8u;
struct ExchangePacket {
    std::uint64_t step=0,geometry=0,face=0;int stage=0;ExchangeKind kind=ExchangeKind::GasSolid;
    int gasCell=-1,solidCell=-1,particleIndex=-1;
    PhysicalReal mass=0,species[Ns]{},condensed[Nc]{},pore[Ns]{},poreSweep[Ns]{};PhysicalVec3 momentum{};
    EnergyReal energy=0,conductive=0,advective=0,pressureWork=0,viscousWork=0,radiation=0;
    unsigned consumerMask=0;

};
struct Tolerances {
    ugkp::diagnostics::DeviceContext* diagnostics=nullptr;
    PhysicalReal absoluteMass=PhysicalReal(1e-14),relativeMass=PhysicalReal(1e-10),absoluteEnergy=PhysicalReal(1e-10),relativeEnergy=PhysicalReal(1e-10);
    PhysicalReal absoluteTemperature=PhysicalReal(1e-10),relativeTemperature=PhysicalReal(1e-12);
    Real absoluteGeometry=1e-14,relativeGeometry=1e-10;
    int maxCouplingIterations=30,maxRetries=12;
};
struct Budget {
    PhysicalReal boundaryMass=0,boundarySpecies[Ns]{},boundaryElements[Ne]{};
    EnergyReal boundaryEnergy=0;
    PhysicalVec3 boundaryMomentum{};
    PhysicalVec3 supportImpulse{};
    EnergyReal supportWork=0,bodyWork=0; Real gclResidual=0;
    Real thinLayerGeometryDefect=0,thinLayerStressDefect=0; EnergyReal numericalEnergyResidual=0;
    PhysicalReal turbulenceOmegaConstraint=0;
    EnergyReal turbulenceInventory=0,turbulenceProduction=0,turbulenceDissipation=0,turbulenceBoundaryFlux=0;
    std::uint64_t consumedPackets=0;
};
}
#endif

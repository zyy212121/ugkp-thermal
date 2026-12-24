#pragma once
#include <cmath>
#include "WedgeGeometry.H"
#include "../gasTransport/GasBuildConfig.H"
#include <utility>
#include <limits>
#include <type_traits>
#include <vector>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#define UGKP_RESIDENT_BOUNDARY_HD __host__ __device__
#else
#define UGKP_RESIDENT_BOUNDARY_HD
#endif

namespace ugkp { namespace boundary {


enum class Kind { Internal,Periodic,Slip,NoSlip,Inlet,Outlet,Interface,Empty };
enum class Geometry : int { Standard=0,Symmetry=1,Wall=2,Processor=3,Empty=4,Cyclic=5,
    standard=Standard,symmetry=Symmetry,wall=Wall,processor=Processor,empty=Empty,cyclic=Cyclic };
enum class Scalar : int { Extrapolated=0,Fixed=1,Total=2 };
enum class Velocity : int { unsupported=-1,Extrapolated=0,Fixed=1,InletOutlet=2,CharacteristicTotal=3,PressureInletOutlet=4,
    zeroGradient=Extrapolated,fixedValue=Fixed,inletOutlet=InletOutlet };
enum class InputScalar : int { unsupported=-1,zeroGradient=0,fixedValue=1,waveTransmissive=2,calculated=3,total=4 };
inline InputScalar scalarOperator(const std::string& name,bool fixesValue,bool wave) {
    if(name=="totalPressure"||name=="totalTemperature")return InputScalar::total;
    if(wave)return InputScalar::waveTransmissive;
    if(fixesValue)return InputScalar::fixedValue;
    if(name=="zeroGradient")return InputScalar::zeroGradient;
    if(name=="calculated")return InputScalar::calculated;
    return InputScalar::unsupported;
}
inline Velocity velocityOperator(const std::string& name,bool fixesValue,bool inletOutlet) {
    if(name=="pressureInletOutletVelocity")return Velocity::PressureInletOutlet;
    if(inletOutlet)return Velocity::InletOutlet;
    if(fixesValue)return Velocity::Fixed;
    if(name=="zeroGradient")return Velocity::Extrapolated;
    return Velocity::unsupported;
}
enum class FunctionKind : int { Constant,Table,Polynomial,FaceValue };
enum class Bounds : int { Clamp,Repeat };
enum Component : int { Density,Ux,Uy,Uz,Pressure,Temperature,SolidFraction,Components };
template<class R> struct TermStorage {
    GpuTime time=0;
    R factor=0,value=0;
    UGKP_RESIDENT_BOUNDARY_HD R coefficient() const {return factor;}
    UGKP_RESIDENT_BOUNDARY_HD void setCoefficient(R x) {factor=x;}
};
template<> struct TermStorage<double> {
    GpuTime time=0;
    double value=0;
    UGKP_RESIDENT_BOUNDARY_HD double coefficient() const {return time;}
    UGKP_RESIDENT_BOUNDARY_HD void setCoefficient(double x) {time=x;}
};
struct Term : TermStorage<GpuReal> {
    UGKP_RESIDENT_BOUNDARY_HD static Term table(GpuTime x,GpuReal y) {
        Term t;t.time=x;t.value=y;return t;
    }
    UGKP_RESIDENT_BOUNDARY_HD static Term polynomial(GpuReal x,GpuReal power) {
        Term t;t.setCoefficient(x);t.value=power;return t;
    }
};
static_assert(sizeof(Term)==2*sizeof(double),"boundary term layout changed");
struct Function {
    FunctionKind kind=FunctionKind::Constant;
    Bounds bounds=Bounds::Clamp;
    int begin=0,count=0;
    GpuReal constant=0;
};
struct Face {
    static constexpr int extrapolateComposition=0;
    static constexpr int fixedComposition=1;
    static constexpr int compositionFunctionBase=2;
    int geometry=0,rhoMode=0,uMode=0,pMode=0,tMode=0;
    int solidMode=-1;
    int wave=0,compositionMode=-1;
    UGKP_RESIDENT_BOUNDARY_HD int compositionFunction()const {
        return compositionMode>=compositionFunctionBase?compositionMode-compositionFunctionBase:-1;
    }
    GpuReal waveGamma=0,waveFieldInf=0,waveLInf=GPU_R(-1e30);
    GpuReal value[Components]{};

    GpuReal pressureGamma=1,temperatureGamma=1;
    int compressiblePressure=0;
    int function[Components]={-1,-1,-1,-1,-1,-1,-1};
};

inline bool prescribesInflow(const Face& f) {
    return f.geometry==0&&(f.uMode==1||f.uMode==2||f.uMode==3||f.uMode==4);
}
struct View {
    const Face* faces=nullptr;
    const Function* functions=nullptr;
    const Term* terms=nullptr;
    int count=0;
    const WedgePatch* wedges=nullptr;
    int wedgeCount=0;
    bool noSwirl=false;
};
struct Definition {
    std::vector<Face> faces;
    std::vector<Function> functions;
    std::vector<Term> terms;
    std::vector<WedgePatch> wedges;
    bool noSwirl=false;
};
inline bool needsCheckpoint(const Definition& d) {
    if(!d.functions.empty() || !d.wedges.empty())return true;
    for(const auto& f:d.faces)if(f.pMode==2||f.tMode==2||f.uMode==4||f.solidMode>=0)return true;
    return false;
}
inline Kind physicalKind(const std::string& name) {
    if(name=="Internal")return Kind::Internal;
    if(name=="Periodic")return Kind::Periodic;
    if(name=="Slip")return Kind::Slip;
    if(name=="NoSlip")return Kind::NoSlip;
    if(name=="Inlet")return Kind::Inlet;
    if(name=="Outlet")return Kind::Outlet;
    if(name=="Interface")return Kind::Interface;
    if(name=="Empty")return Kind::Empty;
    throw std::runtime_error("unsupported physical boundary kind "+name);
}
UGKP_RESIDENT_BOUNDARY_HD inline int geometry(Kind k) {
    return k==Kind::Periodic?5:k==Kind::Slip?1:
        (k==Kind::NoSlip||k==Kind::Interface)?2:k==Kind::Empty?4:0;
}

inline Face prescribed(Kind kind,bool fixedTemperature,double rho,double ux,double uy,
    double uz,double p,double T) {
    Face f;f.geometry=geometry(kind);
    f.compositionMode=kind==Kind::Inlet;
    f.rhoMode=kind==Kind::Inlet;f.uMode=kind==Kind::Inlet||kind==Kind::NoSlip;
    f.pMode=kind==Kind::Inlet||kind==Kind::Outlet;f.tMode=fixedTemperature;
    f.value[Density]=GpuReal(rho);f.value[Ux]=GpuReal(ux);f.value[Uy]=GpuReal(uy);f.value[Uz]=GpuReal(uz);
    f.value[Pressure]=GpuReal(p);f.value[Temperature]=GpuReal(T);return f;
}
inline void validate(const Definition& d) {
    if(d.faces.size()>std::size_t(std::numeric_limits<int>::max())
        ||d.functions.size()>std::size_t(std::numeric_limits<int>::max())
        ||d.terms.size()>std::size_t(std::numeric_limits<int>::max()))
        throw std::runtime_error("boundary definition exceeds 32-bit indexing");
    int end=0;
    bool oppositeSide=false;
    for(const auto& w:d.wedges) {
        if(w.begin<end || w.count<=0 || w.begin>int(d.faces.size())-w.count)
            throw std::runtime_error("invalid or overlapping wedge face range");
        end=w.begin+w.count;
        validateWedge(w);
        for(int f=w.begin;f<end;++f)
            if(d.faces[f].geometry!=int(Geometry::Symmetry))
                throw std::runtime_error("wedge rotation requires a wedge patch");
        if(d.noSwirl && wedgeSide(d.wedges.front(),w)<0) oppositeSide=true;
    }
    if(d.noSwirl&&!oppositeSide)
        throw std::runtime_error("particle.wedgeMean noSwirl requires paired wedge patches");
    for(const auto& f:d.functions) {
        if(f.begin<0||f.count<0||std::size_t(f.begin)+f.count>d.terms.size())
            throw std::runtime_error("boundary function term range is invalid");
        if(f.kind==FunctionKind::Table&&f.count<1)
            throw std::runtime_error("boundary table is empty");
        if(!std::isfinite(f.constant))throw std::runtime_error("nonfinite boundary function");
        for(int j=0;j<f.count;++j) {
            const auto& t=d.terms[f.begin+j];
            if((f.kind==FunctionKind::Polynomial?!std::isfinite(t.coefficient()):!std::isfinite(t.time))||!std::isfinite(t.value))throw std::runtime_error("nonfinite boundary term");
            if(f.kind==FunctionKind::Table&&j&&t.time<=d.terms[f.begin+j-1].time)
                throw std::runtime_error("boundary table times must increase strictly");
        }
    }
    for(const auto& f:d.faces) {
        for(int c=0;c<Components;++c) {
            if(!std::isfinite(f.value[c]))throw std::runtime_error("nonfinite boundary value");
            if(f.function[c]<-1||f.function[c]>=int(d.functions.size()))
                throw std::runtime_error("boundary function index is invalid");
        }
        const int start=f.compositionFunction();
        if(start>=0 && start>int(d.functions.size())-ugkwp::compiledGasSpecies)
            throw std::runtime_error("boundary composition function range is invalid");
        if(f.tMode==int(Scalar::Total)&&(!(f.temperatureGamma>1)||!std::isfinite(f.temperatureGamma)))
            throw std::runtime_error("totalTemperature requires finite gamma > 1");
        if(f.pMode==int(Scalar::Total)&&(!(f.pressureGamma>0)||!std::isfinite(f.pressureGamma)))
            throw std::runtime_error("totalPressure requires finite positive gamma");
    }
}
UGKP_RESIDENT_BOUNDARY_HD inline GpuReal evaluate(const View& v,int index,GpuTime time,GpuReal constant) {
    if(index<0)return constant;
    const auto& f=v.functions[index];
    if(f.kind==FunctionKind::Constant)return f.constant;
    if(f.kind==FunctionKind::FaceValue)return constant;
    const auto* a=v.terms+f.begin;
    if(f.kind==FunctionKind::Polynomial) {
        GpuReal value=0;const GpuReal physicalTime=GpuReal(time);
        for(int i=0;i<f.count;++i)value+=a[i].coefficient()*std::pow(physicalTime,a[i].value);
        return value;
    }
    if(f.bounds==Bounds::Repeat&&f.count>1) {
        const GpuTime span=a[f.count-1].time-a[0].time;
        if(time<a[0].time||time>a[f.count-1].time) {
            time=a[0].time+::fmod(time-a[0].time,span);if(time<a[0].time)time+=span;
        }
    }
    if(time<=a[0].time)return a[0].value;
    if(time>=a[f.count-1].time)return a[f.count-1].value;
    int lo=0,hi=f.count-1;
    while(lo+1<hi){const int mid=(lo+hi)/2;if(a[mid].time<=time)lo=mid;else hi=mid;}
    const GpuReal weight=GpuReal((time-a[lo].time)/(a[hi].time-a[lo].time));
    return a[lo].value+weight*(a[hi].value-a[lo].value);
}
template<class...>using Void=void;
template<class State,class=void>struct Capability:std::false_type{};
template<class State>struct Capability<State,Void<decltype(std::declval<State>().gasBoundaryProgram)>>:std::true_type{};
}}

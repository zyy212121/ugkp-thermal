#pragma once
#include "ParticleRestartIO.H"
#include "PrecisionBuild.H"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace Foam { namespace gpuThermalRestart {
inline constexpr std::uint32_t maximumChunkParticles=262144u;
using NativeProfile=std::conditional_t<ugkp::precision::compiledBits==32,float,double>;
using ugkp::particleRestart::littleEndian;
using ugkp::particleRestart::readArray;
using ugkp::particleRestart::writeArray;

template<class Disk,class View,class Op>
void fields(const View& v,std::size_t begin,std::size_t count,Op op)
{
    const auto field=[&](auto* p,std::size_t b,std::size_t n){
        using T=std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
        op(p,b,n,T{});
    };
    const auto profile=[&](auto* p,std::size_t b,std::size_t n){op(p,b,n,Disk{});};
#include "GpuParticleRestartFields.inl"
    field(v.pColdEnthalpyDatum,begin,count);
    field(v.pColdProfileRemainder,begin,count);
    field(v.pColdReboundEnergy,begin,count);
    if constexpr(std::is_same_v<Disk,float>)profile(v.pThermalEnthalpyResidual,begin,count);
}
template<class View> void validate(const View& v)
{
    fields<NativeProfile>(v,0,v.count,[](const auto* p,std::size_t,std::size_t n,auto){
        if(n&&!p)throw std::runtime_error("missing restart field");
    });
}
template<class Disk,class Memory>
void readStored(std::istream& is,Memory* p,std::size_t b,std::size_t n)
{
    if(!n)return;
    if(!p)throw std::runtime_error("missing particle restart destination");
    if constexpr(std::is_same_v<Disk,Memory>)readArray(is,p,b,n);
    else {
        std::vector<Disk> data(n);readArray(is,data.data(),0,n);
        std::copy(data.begin(),data.end(),p+b);
    }
}
template<class Disk,class Memory,class Zero>
void writeStored(std::ostream& os,const Memory* p,std::size_t b,std::size_t n,const Zero& zero)
{
    if(!n)return;
    if(!p){zero(os,n*sizeof(Disk));return;}
    if constexpr(std::is_same_v<Disk,Memory>)writeArray(os,p,b,n);
    else {
        std::vector<Disk> data(n);
        std::copy_n(p+b,n,data.begin());writeArray(os,data.data(),0,n);
    }
}
} }

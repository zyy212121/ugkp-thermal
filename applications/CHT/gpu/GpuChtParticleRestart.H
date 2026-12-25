#pragma once
#include "../../../common/GpuThermalParticleRestartCodec.H"
#include <string>
namespace Foam { namespace gpuChtRestart {
struct ConstView
{
    std::size_t count;
    const double* px;
    const double* py;
    const double* pz;
    const double* pux;
    const double* puy;
    const double* puz;
    const double* pT;
    const double* pTheta;
    const double* pd;
    const double* pm;
    const std::int32_t* pCellId;
    const std::int32_t* pStatus;
    const std::uint64_t* pRng;
    const std::uint64_t* pOrigId;
    const std::uint8_t* pStuck;
    const std::int32_t* pStuckFaceId;
    const double* pDepositionArea;
    const double* pContactDuration;
    const double* pContactMaximumArea;
    const double* pContactPeakFraction;
    const double* pColdNodeSpecificEnthalpy;
    const double* pColdRingSolidMass;
    const double* pColdFrozenArea;
    const double* pColdContactAge;
    const double* puxOld;
    const double* puyOld;
    const double* puzOld;
    const double* pThermalEnthalpyResidual = nullptr;
    const double* pColdEnthalpyDatum = nullptr;
    const double* pColdProfileRemainder = nullptr;
    const double* pColdReboundEnergy = nullptr;
};

struct MutableView
{
    std::size_t count;
    double* px;
    double* py;
    double* pz;
    double* pux;
    double* puy;
    double* puz;
    double* pT;
    double* pTheta;
    double* pd;
    double* pm;
    std::int32_t* pCellId;
    std::int32_t* pStatus;
    std::uint64_t* pRng;
    std::uint64_t* pOrigId;
    std::uint8_t* pStuck;
    std::int32_t* pStuckFaceId;
    double* pDepositionArea;
    double* pContactDuration;
    double* pContactMaximumArea;
    double* pContactPeakFraction;
    double* pColdNodeSpecificEnthalpy;
    double* pColdRingSolidMass;
    double* pColdFrozenArea;
    double* pColdContactAge;
    double* puxOld;
    double* puyOld;
    double* puzOld;
    double* pThermalEnthalpyResidual = nullptr;
    double* pColdEnthalpyDatum = nullptr;
    double* pColdProfileRemainder = nullptr;
    double* pColdReboundEnergy = nullptr;
};

static constexpr std::size_t coldWallAxialNodeCount = 8u;
static constexpr std::size_t coldWallRadialRingCount = 8u;

// reboundEnergy: the payload carries pColdReboundEnergy (header flag REBOUND); older files read it as zero.
template<class Label> struct ParticleHeader { Label count{};std::uint32_t chunk{};bool fp32{};bool reboundEnergy{}; };
template<class Label> ParticleHeader<Label> readHeader(std::istream& is)
{
    ParticleHeader<Label> h;std::string tag;
    if(!(is>>tag))throw std::runtime_error("missing CHT particle header");
    if(tag!="FP32"&&tag!="FP64")throw std::runtime_error("CHT particle restart header must name FP32 or FP64");
    h.fp32=tag=="FP32";
    if(!(is>>h.count>>h.chunk)||h.count<0||!h.chunk||h.chunk>gpuThermalRestart::maximumChunkParticles)
        throw std::runtime_error("invalid CHT particle restart header");
    char end=0;is.get(end);
    if(end==' '){
        std::string flag;
        if(!(is>>flag)||flag!="REBOUND")throw std::runtime_error("unknown CHT particle restart header flag");
        h.reboundEnergy=true;is.get(end);
    }
    if(end=='\r')is.get(end);
    if(end!='\n')throw std::runtime_error("invalid CHT particle restart header terminator");
    return h;
}
template<class Disk> void readBinaryPayload(std::istream& is,std::uint32_t bound,const MutableView& v,bool reboundEnergy=true)
{
    namespace wire=gpuThermalRestart;
    for(std::size_t b=0;b<v.count;){
        std::uint32_t n=0;wire::readArray(is,&n,0,1);
        if(!n||n>bound||n>v.count-b)throw std::runtime_error("invalid CHT particle chunk length");
        wire::fields<Disk>(v,b,n,[&](auto* p,std::size_t first,std::size_t count,auto disk){
            if(!reboundEnergy&&static_cast<const void*>(p)==static_cast<const void*>(v.pColdReboundEnergy))return;
            wire::readStored<decltype(disk)>(is,p,first,count);
        });
        if(!reboundEnergy&&v.pColdReboundEnergy)std::fill_n(v.pColdReboundEnergy+b,n,0.);
        if constexpr(std::is_same_v<Disk,double>){
            if(v.pThermalEnthalpyResidual)std::fill_n(v.pThermalEnthalpyResidual+b,n,0.);
        }
        const auto representable=[](double value){
            return std::isfinite(value)&&std::isfinite(gpuThermalRestart::NativeProfile(value));
        };
        for(std::size_t i=b;i<b+n;++i)
        {
            const double energy=v.pColdReboundEnergy ? v.pColdReboundEnergy[i] : 0;
            if (!(energy>=0 && energy<=1) || (energy>0 && !(gpuThermalRestart::NativeProfile(energy)>0)))
                throw std::runtime_error("invalid cold-wall rebound energy fraction");
            if(!representable(v.pColdEnthalpyDatum[i])||!representable(v.pColdProfileRemainder[i])||
               (v.pThermalEnthalpyResidual&&!representable(v.pThermalEnthalpyResidual[i])))
                throw std::runtime_error("particle restart enthalpy datum or remainder outside compiled precision");
        }
        b+=n;
    }
}
template<class Missing> void writeCurrent(std::ostream& os,const ConstView& v,const Missing& missing)
{
    namespace wire=gpuThermalRestart;
    using Disk=wire::NativeProfile;
    os<<(std::is_same_v<Disk,float>?"FP32":"FP64")<<' '<<v.count<<' '<<wire::maximumChunkParticles<<" REBOUND\n";
    for(std::size_t b=0;b<v.count;){
        const std::uint32_t n=std::min<std::size_t>(wire::maximumChunkParticles,v.count-b);
        wire::writeArray(os,&n,0,1);
        wire::fields<Disk>(v,b,n,[&](const auto* p,std::size_t first,std::size_t count,auto disk){
            wire::writeStored<decltype(disk)>(os,p,first,count,missing);
        });
        b+=n;
    }
    if(!os.good())throw std::runtime_error("failed writing CHT particle restart");
}

} }

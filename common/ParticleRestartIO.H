#pragma once
#include "ParticleSamplingHistory.H"
#include <cstdint>
#include <cstring>
#include <limits>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace ugkp::particleRestart {
inline bool littleEndian()
{ const std::uint16_t one=1; return *reinterpret_cast<const unsigned char*>(&one)==1; }
template<class T> inline void writeArray(std::ostream& os,const T* p,std::size_t begin,std::size_t n)
{
    if (!n) return;
    if (!p) throw std::runtime_error("missing restart source field");
    if (littleEndian() || sizeof(T)==1) os.write(reinterpret_cast<const char*>(p+begin),n*sizeof(T));
    else for (std::size_t i=begin;i<begin+n;++i)
    {
        const char* bytes=reinterpret_cast<const char*>(p+i);
        for (std::size_t j=sizeof(T);j;--j) os.put(bytes[j-1]);
    }
    if (!os.good()) throw std::runtime_error("failed writing restart field");
}
template<class T> inline void readArray(std::istream& is,T* p,std::size_t begin,std::size_t n)
{
    if (!n) return;
    if (!p) throw std::runtime_error("missing restart destination field");
    if (littleEndian() || sizeof(T)==1) is.read(reinterpret_cast<char*>(p+begin),n*sizeof(T));
    else for (std::size_t i=begin;i<begin+n;++i)
    {
        char* bytes=reinterpret_cast<char*>(p+i);
        for (std::size_t j=sizeof(T);j;--j) is.get(bytes[j-1]);
    }
    if (!is.good()) throw std::runtime_error("truncated restart field");
}

inline void writeSamplingHistory(std::ostream& os,std::size_t count,const double* clocks,
    std::size_t sources,const unsigned long long* serials)
{
    const std::uint64_t header[]={ugkp::exchange::samplingHistoryTag,count,sources};
    writeArray(os,header,0,3);
    writeArray(os,clocks,0,count);
    writeArray(os,serials,0,sources);
}
inline bool finiteBinary64(double value)
{
    static_assert(sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
    std::uint64_t bits;
    std::memcpy(&bits,&value,sizeof(bits));
    constexpr std::uint64_t exponent=0x7ff0000000000000ULL;
    return (bits & exponent)!=exponent;
}
inline void validateSamplingHistory(std::size_t count,const double* clocks,
    std::size_t sources,const unsigned long long* serials)
{
    for (std::size_t i=0;i<count;++i)
        if (!finiteBinary64(clocks[i]) || !ugkp::exchange::validEddyClock(clocks[i]))
            throw std::runtime_error("invalid particle eddy clock");
    for (std::size_t j=0;j<sources;++j)
        if (serials[j]>ugkp::exchange::injectionSerialLimit)
            throw std::runtime_error("invalid particle injection sequence");
}
inline void readSamplingHistory(std::istream& is,std::size_t count,double* clocks,
    std::size_t sources,unsigned long long* serials)
{
    std::uint64_t header[3]{};
    readArray(is,header,0,3);
    if (header[0]!=ugkp::exchange::samplingHistoryTag || header[1]!=count || header[2]!=sources)
        throw std::runtime_error("invalid particle sampling history header");
    readArray(is,clocks,0,count);
    readArray(is,serials,0,sources);
    if (is.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("unexpected data after particle sampling history");
    validateSamplingHistory(count,clocks,sources,serials);
}

}

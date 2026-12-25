#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace ugkp::exchange {
inline constexpr std::uint64_t samplingHistoryTag=0x314445504b475555ULL;
inline constexpr unsigned long long firstInjectedIdentity=1ULL<<31;
inline constexpr unsigned long long injectionSerialLimit=(1ULL<<40)-firstInjectedIdentity;
inline constexpr int injectionSourceLimit=1<<24;

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr unsigned long long injectedParticleId(int source,unsigned long long serial)
{
    return (static_cast<unsigned long long>(source)<<40) | (firstInjectedIdentity+serial);
}

inline bool validEddyClock(double clock) { return clock>=0. && clock<0x1p64; }

struct ParticleSamplingHistory {
    std::vector<double> clocks;
    std::vector<unsigned long long> serials;

    template<class Particles>
    void initialize(const Particles& particles,std::size_t sources,bool dispersion) {
        clocks.assign(dispersion ? particles.size() : 0,0);
        serials.assign(sources,0);
        for(const auto& p:particles) {
            const auto index=p.id>>40;
            const auto serial=p.id&((1ULL<<40)-1);
            if(index<sources && serial>=firstInjectedIdentity)
                serials[index]=std::max(serials[index],serial-firstInjectedIdentity+1);
        }
    }
    bool matches(std::size_t count,std::size_t sources) const {
        return clocks.size()==count && serials.size()==sources;
    }
};
}

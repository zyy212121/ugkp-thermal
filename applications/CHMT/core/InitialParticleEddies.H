#pragma once
#include "HostState.H"
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace chmt {
enum class ParticleIdentitySource { input, slotCheckpoint };

inline void initializeParticleEddies(HostState& state,ParticleIdentitySource source)
{
    auto& particles=state.particles;
    std::unordered_set<std::uint64_t> used;
    used.reserve(particles.size());
    std::vector<std::size_t> repeated;
    for(std::size_t i=0;i<particles.size();++i){
        const auto id=particles[i].id;
        if(used.insert(id).second)continue;
        if(source==ParticleIdentitySource::input)
            throw std::runtime_error("eddyInteraction requires unique initial particle IDs, repeated "+std::to_string(id));
        repeated.push_back(i);
    }
    std::uint64_t next=ugkp::exchange::firstInjectedIdentity;
    for(const auto i:repeated){
        auto& id=particles[i].id;
        const auto origin=(id>>40)<<40;
        do {
            if(!next)throw std::runtime_error("particle eddy identity space exhausted");
            id=origin|--next;
        } while(!used.insert(id).second);
    }
    state.particleEddies.initialize(particles,state.particleSourceFaces.size());
}
}

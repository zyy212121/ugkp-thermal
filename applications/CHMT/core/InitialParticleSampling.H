#pragma once
#include "HostState.H"
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace chmt {
inline void initializeParticleSampling(HostState& state,bool dispersion)
{
    const auto& particles=state.particles;
    std::unordered_set<std::uint64_t> used;
    used.reserve(particles.size());
    for(const auto& particle:particles)
        if(!used.insert(particle.id).second)
            throw std::runtime_error("duplicate initial particle ID "+std::to_string(particle.id));
    state.particleSampling.initialize(particles,state.particleSourceFaces.size(),dispersion);
}
}

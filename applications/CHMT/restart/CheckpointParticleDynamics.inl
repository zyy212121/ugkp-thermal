constexpr std::uint64_t particleDynamicsTag=0x314e5944504b4755ULL;

template<class Archive,class Dynamics>
void visitParticleDynamics(Archive& a,Dynamics& d){
    a(d.wallProfile);a(d.wallDrag);a(d.dispersion);a(d.lift);a(d.dispersionTimeScale);
}
void encodeParticleDynamics(Encoder& a,const ugkp::exchange::Dynamics& d){
    if(!d.active())return;
    a.integer(particleDynamicsTag,8);
    visitParticleDynamics(a,d);
}
void decodeParticleDynamics(Decoder& a,ugkp::exchange::Dynamics& d){
    if(a.integer(8)!=particleDynamicsTag)
        throw std::runtime_error("CHMT particle dynamics configuration tag mismatch");
    visitParticleDynamics(a,d);
    if(d.dispersion&&(!ugkp::particleRestart::finiteBinary64(d.dispersionTimeScale)||!(d.dispersionTimeScale>0)))
        throw std::runtime_error("invalid CHMT particle eddy time scale");
}
template<class Archive>
void encodeParticleSampling(Archive& a,const HostState& state,bool dispersion){
    const auto& h=state.particleSampling;
    if(!h.matches(dispersion ? state.particles.size() : 0,state.particleSourceFaces.size()))
        throw std::runtime_error("CHMT particle sampling history extent mismatch");
    a.integer(ugkp::exchange::samplingHistoryTag,8);
    a.integer(h.clocks.size(),8);a.integer(h.serials.size(),8);
    for(const auto& clock:h.clocks)a(clock);
    for(const auto serial:h.serials)a.integer(serial,8);
}
void decodeParticleSampling(Decoder& a,HostState& state,bool dispersion){
    const auto count=dispersion ? state.particles.size() : 0,sources=state.particleSourceFaces.size();
    if(a.integer(8)!=ugkp::exchange::samplingHistoryTag||a.integer(8)!=count||a.integer(8)!=sources||
       sources>ugkp::exchange::injectionSourceLimit||count+sources>(a.limit-a.offset)/8)
        throw std::runtime_error("invalid CHMT particle sampling history header");
    auto& h=state.particleSampling;
    h.clocks.resize(count);h.serials.resize(sources);
    for(auto& clock:h.clocks)a(clock);
    for(auto& serial:h.serials)serial=a.integer(8);
    ugkp::particleRestart::validateSamplingHistory(count,h.clocks.data(),sources,h.serials.data());
    for(const auto& p:state.particles){
        const auto source=p.id>>40;
        const auto serial=p.id&((1ULL<<40)-1);
        if(source<sources&&serial>=ugkp::exchange::firstInjectedIdentity+h.serials[source])
            throw std::runtime_error("CHMT particle identity overlaps the next injection sequence");
    }
}

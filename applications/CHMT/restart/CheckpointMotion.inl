// Optional extension following the legacy state payload. Single-policy
// checkpoints retain their previous wire layout.
constexpr std::uint64_t thermalCarryTag=0x315248544d484343ULL;

template<class Archive>
void writeMotionCarry(Archive& a,const HostState& state){
    if(!state.thermalSweepRemainder.empty()){
        a.integer(thermalCarryTag,8);
        a(state.thermalSweepRemainder);
    }
}

void readMotionCarry(Decoder& a,MeshMotionPolicy saved,MeshMotionPolicy active,HostState& state){
    const auto start=a.offset;
    if(a.limit-start>=8 && a.integer(8)==thermalCarryTag){
        a(state.thermalSweepRemainder);
        if(state.thermalSweepRemainder.size()!=state.surface.area.size())
            throw std::runtime_error("checkpoint thermal sweep remainder layout mismatch");
    }else a.offset=start;
    if(saved==MeshMotionPolicy::ThermalExpansion && active==MeshMotionPolicy::CoupledRecessionThermalExpansion){
        state.thermalSweepRemainder=std::move(state.solidSweepRemainder);
        state.solidSweepRemainder.clear();
    }else if(active!=MeshMotionPolicy::CoupledRecessionThermalExpansion && !state.thermalSweepRemainder.empty()){
        if(state.solidSweepRemainder.empty())state.solidSweepRemainder.resize(state.thermalSweepRemainder.size());
        if(state.solidSweepRemainder.size()!=state.thermalSweepRemainder.size())
            throw std::runtime_error("checkpoint material sweep remainder layout mismatch");
        for(std::size_t f=0;f<state.thermalSweepRemainder.size();++f)
            state.solidSweepRemainder[f]+=state.thermalSweepRemainder[f];
        state.thermalSweepRemainder.clear();
    }
}

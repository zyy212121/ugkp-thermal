template<class Archive>
void encodeParticleHistory(Archive& a,const ugkp::thermal::ParticleThermalHistory& h)
{
    a(h.initialized);a(h.status);a(double(h.temperature));a(h.theta);a(double(h.specificEnthalpyResidual));
    a(h.savedVelocity);a(h.contactMaximumArea);a(h.contactPeakFraction);
    for(const auto node:h.coldNodeSpecificEnthalpy){
        if constexpr(sizeof(GpuReal)==sizeof(float)){
            const float value=node;std::uint32_t bits;
            std::memcpy(&bits,&value,4);a.integer(bits,4);
        }else a(double(node));
    }
    a(h.coldRingSolidMass);a(h.coldFrozenArea);a(h.coldContactAge);
    a(double(h.coldEnthalpyDatum));a(double(h.coldProfileRemainder));a(double(h.coldReboundEnergy));
}
void decodeParticleHistory(Decoder& a,ParticleQ& p,int contactModel,bool fp32Nodes)
{
    auto& h=p.thermal;double temperature=0,carry=0,datum=0,remainder=0;
    a(h.initialized);a(h.status);a(temperature);a(h.theta);a(carry);
    h.temperature=GpuReal(temperature);
    a(h.savedVelocity);a(h.contactMaximumArea);a(h.contactPeakFraction);
    for(auto& node:h.coldNodeSpecificEnthalpy){
        if(fp32Nodes){
            const std::uint32_t bits=static_cast<std::uint32_t>(a.integer(4));
            float value;std::memcpy(&value,&bits,4);node=value;
        }else{double value;a(value);node=GpuReal(value);}
    }
    a(h.coldRingSolidMass);a(h.coldFrozenArea);a(h.coldContactAge);a(datum);a(remainder);
    double energy=0;
    a(energy);
    if(!(energy>=0 && energy<=1) || (energy>0 && !(GpuReal(energy)>0)))
        throw std::runtime_error("invalid cold-wall rebound energy fraction in checkpoint");
    h.coldReboundEnergy=GpuReal(energy);
    h.coldEnthalpyDatum=GpuReal(datum);h.coldProfileRemainder=GpuReal(remainder);
    if(!std::isfinite(h.coldEnthalpyDatum)||!std::isfinite(h.coldProfileRemainder)||!std::isfinite(carry))
        throw std::runtime_error("non-finite particle enthalpy datum or remainder in checkpoint");
    if(!(p.state&&contactModel==3))
        ugkwp::particleRestart::importParticleThermalHistory(p,temperature,carry);
}

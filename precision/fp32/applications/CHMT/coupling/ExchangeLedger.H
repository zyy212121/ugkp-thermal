#ifndef CHMT_COUPLING_EXCHANGELEDGER_H
#define CHMT_COUPLING_EXCHANGELEDGER_H
#include "core/Configuration.H"
#include <string>
namespace chmt {
struct PacketDelta { GasQ gas{};SolidQ solid{};PhysicalReal particleMass=0;EnergyReal particleEnergy=0;PhysicalVec3 particleMomentum{}; };
CHMT_HD inline unsigned requiredConsumers(ExchangeKind kind) {
    switch(kind){
    case ExchangeKind::GasSolid:case ExchangeKind::PoreGas:return ConsumeGas|ConsumeSolid;
    case ExchangeKind::ParticleGas:return ConsumeParticle|ConsumeGas;
    case ExchangeKind::ParticleWall:return ConsumeParticle|ConsumeSolid;
    }return 0;
}
CHMT_HD inline PacketDelta packetDelta(const ExchangePacket& p) {
    PacketDelta d{};
    if(requiredConsumers(p.kind)&ConsumeGas){
        d.gas.mass=p.mass;d.gas.momentum=p.momentum;d.gas.energy=p.energy;
        for(int s=0;s<Ns;++s)d.gas.species[s]=p.species[s];
    }
    if(requiredConsumers(p.kind)&ConsumeSolid){
        const PhysicalReal sign=p.kind==ExchangeKind::ParticleWall?1:-1;
        for(int c=0;c<Nc;++c)d.solid.condensed[c]=sign*p.condensed[c];
        for(int s=0;s<Ns;++s)d.solid.pore[s]=sign*p.pore[s];
        d.solid.energy=EnergyReal(sign)*p.energy;
    }
    if(requiredConsumers(p.kind)&ConsumeParticle){
        d.particleMass=-p.mass;d.particleEnergy=-p.energy;d.particleMomentum=-p.momentum;
    }
    return d;
}


CHMT_HD inline bool hasPacketTransfer(const ExchangePacket& p) {
    if(p.mass!=0||p.momentum.x!=0||p.momentum.y!=0||p.momentum.z!=0
        ||p.energy!=0||p.conductive!=0||p.advective!=0||p.pressureWork!=0
        ||p.viscousWork!=0||p.radiation!=0)return true;
    for(int s=0;s<Ns;++s)if(p.species[s]!=0||p.pore[s]!=0||p.poreSweep[s]!=0)return true;
    for(int c=0;c<Nc;++c)if(p.condensed[c]!=0)return true;
    return false;
}


CHMT_HD bool validatePacketMath(const ExchangePacket&,const Tolerances&,DeviceStatus* status=nullptr);






}
#include "ExchangeLedger.C"
#endif

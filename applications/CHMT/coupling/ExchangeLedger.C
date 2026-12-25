#ifndef CHMT_COUPLING_EXCHANGELEDGER_IMPLEMENTATION
#define CHMT_COUPLING_EXCHANGELEDGER_IMPLEMENTATION
#include "ExchangeLedger.H"
#include "core/AuditArithmetic.H"
namespace chmt {
using PacketArithmetic=FieldArithmetic<PhysicalReal>;
CHMT_HD inline bool packetFailure(DeviceStatus* status,const ExchangePacket& p,ErrorCode code,PhysicalReal value,ugkp::diagnostics::DeviceContext* diagnostics=nullptr,ugkp::diagnostics::Code detail=ugkp::diagnostics::Code::InvalidPhysicalState) {

    int index=p.gasCell>=0?p.gasCell:p.solidCell;
    if(diagnostics){
        using namespace ugkp::diagnostics;
        const Code fatalCode=code==ErrorCode::Nonfinite?Code::NonFinite:
            code==ErrorCode::InvalidInput?Code::MissingOperator:detail;
        recordFatal(diagnostics,makeRecord(fatalCode,4301,38,p.stage,EntityKind::Face,index,-1,value));
    }
    return failStatus(status,code,index,value,ErrorLocation::Face);
}
CHMT_HD inline bool packetClose(PhysicalReal value,PhysicalReal target,PhysicalReal absolute,PhysicalReal relative,PhysicalReal scale) {
    if(!finite(value)||!finite(target)||!finite(absolute)||!finite(relative)||!finite(scale)||absolute<0||relative<0||scale<0)return false;
    const PhysicalReal residual=PacketArithmetic::difference(value,target);
    const PhysicalReal tolerance=PacketArithmetic::rawTolerance(absolute,relative,maxValue(scale,maxValue(absValue(value),absValue(target))));
    return finite(residual)&&finite(tolerance)&&absValue(residual)<=tolerance;
}
CHMT_HD inline void packetResidual(ugkp::diagnostics::DeviceContext* diagnostics,PhysicalReal observed,PhysicalReal reference,int index=-1,int stage=0) {
    using namespace ugkp::diagnostics;
    recordWarning(diagnostics,makeRecord(Code::ConservationResidual,4302,38,stage,
        EntityKind::Face,index,-1,observed,reference,observed,Quantity::Conservation));
}
CHMT_HD inline bool validatePacketMath(const ExchangePacket& p,const Tolerances& tol,DeviceStatus* status) {
    const unsigned required=requiredConsumers(p.kind);
    if(required==0||p.stage<0||p.stage>1||(p.consumerMask&~required)!=0)
        return packetFailure(status,p,ErrorCode::Packet,p.consumerMask,tol.diagnostics);
    if(((required&ConsumeGas)&&p.gasCell<0)||((required&ConsumeSolid)&&p.solidCell<0)
        ||((required&ConsumeParticle)&&p.particleIndex<0))
        return packetFailure(status,p,ErrorCode::Packet,-1,tol.diagnostics,ugkp::diagnostics::Code::InvalidIndex);
    const PhysicalReal fields[]={p.mass,p.momentum.x,p.momentum.y,p.momentum.z,p.energy,p.conductive,
        p.advective,p.pressureWork,p.viscousWork,p.radiation};
    for(int field=0;field<10;++field)if(!finite(fields[field]))
        return packetFailure(status,p,ErrorCode::Nonfinite,fields[field],tol.diagnostics);
    PhysicalReal sum=0,scale=0,donor=0,donorScale=0;
    for(int s=0;s<Ns;++s){
        if(!finite(p.species[s])||!finite(p.pore[s])||!finite(p.poreSweep[s]))return packetFailure(status,p,ErrorCode::Nonfinite,!finite(p.species[s])?p.species[s]:!finite(p.pore[s])?p.pore[s]:p.poreSweep[s],tol.diagnostics);
        if(p.kind!=ExchangeKind::PoreGas&&p.poreSweep[s]!=0)return packetFailure(status,p,ErrorCode::Packet,p.poreSweep[s],tol.diagnostics);
        sum=PacketArithmetic::add(sum,p.species[s]);scale=PacketArithmetic::add(scale,absValue(p.species[s]));donor=PacketArithmetic::add(donor,p.pore[s]);donorScale=PacketArithmetic::add(donorScale,absValue(p.pore[s]));
    }
    for(int c=0;c<Nc;++c){if(!finite(p.condensed[c]))return packetFailure(status,p,ErrorCode::Nonfinite,p.condensed[c],tol.diagnostics);donor=PacketArithmetic::add(donor,p.condensed[c]);donorScale=PacketArithmetic::add(donorScale,absValue(p.condensed[c]));}

    if(p.kind==ExchangeKind::ParticleWall){
        if(scale!=0)return packetFailure(status,p,ErrorCode::Composition,scale,tol.diagnostics);
    }else if(!packetClose(sum,p.mass,tol.absoluteMass,tol.relativeMass,scale))packetResidual(tol.diagnostics,sum,p.mass,-1,p.stage);
    if((required&ConsumeSolid)&&!packetClose(donor,p.mass,tol.absoluteMass,tol.relativeMass,donorScale))
        packetResidual(tol.diagnostics,donor,p.mass,p.solidCell,p.stage);
    if(!(required&ConsumeSolid)&&donorScale!=0)return packetFailure(status,p,ErrorCode::Packet,donorScale,tol.diagnostics);
    if(p.kind==ExchangeKind::PoreGas){
        for(int c=0;c<Nc;++c)if(p.condensed[c]!=0)return packetFailure(status,p,ErrorCode::Packet,p.condensed[c],tol.diagnostics);
        for(int s=0;s<Ns;++s)if(!packetClose(p.pore[s],p.species[s],tol.absoluteMass,tol.relativeMass,absValue(p.species[s])))
            packetResidual(tol.diagnostics,p.pore[s],p.species[s],p.solidCell,p.stage);
    }
    const EnergyReal energyParts[]={p.conductive,p.advective,p.pressureWork,p.viscousWork,p.radiation};
    EnergyReal parts=energyParts[0],partScale=absValue(energyParts[0]);
    for(int i=1;i<5;++i){
        parts=energyArithmetic::add(parts,energyParts[i]);
        partScale=energyArithmetic::add(partScale,absValue(energyParts[i]));
    }
    if(!packetClose(parts,p.energy,tol.absoluteEnergy,tol.relativeEnergy,partScale))packetResidual(tol.diagnostics,parts,p.energy,-1,p.stage);
    return true;
}
CHMT_HD inline bool inventoryFailure(ugkp::diagnostics::DeviceContext* diagnostics,PhysicalReal value) {
    if(diagnostics){
        using namespace ugkp::diagnostics;
        recordFatal(diagnostics,makeRecord(finite(value)?Code::InvalidPhysicalState:Code::NonFinite,
            4303,38,0,EntityKind::None,-1,-1,value));
    }
    return false;
}
CHMT_HD inline bool validSolidInventory(const SolidQ& q,ugkp::diagnostics::DeviceContext* diagnostics=nullptr) {
    if(!finite(q.energy))return inventoryFailure(diagnostics,q.energy);
    if(!finite(q.porosity)||q.porosity<0||q.porosity>=1)return inventoryFailure(diagnostics,q.porosity);
    PhysicalReal mass=0;for(int c=0;c<Nc;++c){if(!finite(q.condensed[c])||q.condensed[c]<0)return inventoryFailure(diagnostics,q.condensed[c]);mass=PacketArithmetic::add(mass,q.condensed[c]);}
    for(int s=0;s<Ns;++s){if(!finite(q.pore[s])||q.pore[s]<0)return inventoryFailure(diagnostics,q.pore[s]);mass=PacketArithmetic::add(mass,q.pore[s]);}
    for(int r=0;r<Nr;++r)if(!finite(q.progress[r])||q.progress[r]<0)return inventoryFailure(diagnostics,q.progress[r]);
    if(!finite(mass))packetResidual(diagnostics,mass,0);
    if(mass==0&&q.energy!=0)packetResidual(diagnostics,q.energy,0);
    return true;
}
}
#endif

#ifndef CHMT_COUPLING_INTERVALCONTRACTS_H
#define CHMT_COUPLING_INTERVALCONTRACTS_H

#include "core/HostState.H"
#include "coupling/WindowTime.H"
#include "coupling/CouplingWindow.H"
#include "coupling/ExchangeLedger.H"
#include <algorithm>
#include <set>
#include <map>
#include <tuple>
#include <utility>
#include <functional>
#include <stdexcept>

namespace chmt {

// Geometry and mechanical load work for one accepted material correction.
// Face sweeps have gas-owner orientation. Optional normal work is positive
// into the solid, in surface slot order. Neither is a thermal source.
struct GasMeshCorrection {
    std::vector<Real> sweep,normalWork;
};

struct WallFaceSample {
    PhysicalReal temperature=0,temperatureLow=0; PhysicalVec3 velocity{};
    ExchangeKind primaryKind=ExchangeKind::GasSolid;
    PhysicalReal speciesRate[Ns]{},condensedRate[Nc]{},poreRate[Ns]{},poreSweepRate[Ns]{},poreReference[Ns]{};
    EnergyReal radiationFlux=0;PhysicalReal solidNormalVelocity=0,normalVelocity=0;
    PhysicalReal materialEffusivity=0;
    PhysicalReal shearStrengthRatio=1;
};
struct WallKnot {
    Real time=0; WindowTime localTime{-1}; std::vector<WallFaceSample> faces{};
    std::vector<Vec3> gasPoints{},solidPoints{};
};
struct MaterialReserveKnot {
    Real time=0; WindowTime localTime{-1};
    std::vector<SolidQ> cumulativeSolid{};
};
struct MaterialDonorPlan { CouplingInterval interval{}; std::vector<MaterialReserveKnot> knots{}; };
struct WallProgram { CouplingInterval interval{}; SurfaceMesh surface{}; std::vector<WallKnot> knots{}; MaterialDonorPlan donorPlan{}; };
template<class Knot> inline WindowTime knotOffset(const CouplingInterval& interval,const Knot& knot){
    return knot.localTime>=WindowTime{}?knot.localTime:windowOffset(interval.begin,knot.time);
}
inline WindowTime intervalDuration(const CouplingInterval& interval){return windowOffset(interval.begin,interval.end);}
struct GasWallMatchingSample {
    EnergyReal pressure=0,mechanicalPressure=0;
    ugkwp::gaswall::WallMatchingState<EnergyReal,Ns> state{};
};
struct GasIntervalRecord {
    std::uint64_t microSequence=0; Real begin=0,end=0,actualDt=0;
    WindowTime localBegin{-1},localEnd{-1};
    Real gasTraceTime=-1;
    std::uint64_t gasGeometry=0,solidGeometry=0;
    std::vector<ExchangePacket> packets{};
    std::vector<GasPrimitive> gasTrace{};
    std::vector<GasGradient> gasGradient{};
    std::vector<PhysicalVec3> gasTraction{};
    ugkp::SharedSnapshotVector<WallFaceSample> gasAcceptedWall{};
    std::vector<GasWallMatchingSample> gasWallMatching{};
    std::vector<EnergyReal> radiationEnergy{};
    std::vector<unsigned> radiationReceiver{};
};

inline bool intervalFailure(std::string& error,const char* text){error=text;return false;}
inline bool validCouplingInterval(const CouplingInterval& w){
    return finite(w.begin)&&finite(w.end)&&w.begin>=0&&w.end>w.begin;
}
inline unsigned intervalProducerMask(ExchangeKind kind){
    if(kind==ExchangeKind::ParticleWall)return ConsumeParticle;
    if(kind==ExchangeKind::ParticleGas)return ConsumeParticle|ConsumeGas;
    return ConsumeGas;
}

CHMT_HD inline ExchangePacket scaledIntervalPacket(const ExchangePacket& p,Real inputScale){
    const PhysicalReal scale=PhysicalReal(inputScale);
    ExchangePacket q=p;
    q.mass*=scale;q.momentum=q.momentum*scale;q.energy*=EnergyReal(scale);
    q.conductive*=EnergyReal(scale);q.advective*=EnergyReal(scale);q.pressureWork*=EnergyReal(scale);
    q.viscousWork*=EnergyReal(scale);q.radiation*=EnergyReal(scale);
    for(int s=0;s<Ns;++s){q.species[s]*=scale;q.pore[s]*=scale;q.poreSweep[s]*=scale;}
    for(int c=0;c<Nc;++c)q.condensed[c]*=scale;
    return q;
}
CHMT_HD inline ExchangePacket subtractIntervalPacket(const ExchangePacket& p,const ExchangePacket& used){
    ExchangePacket q=p;
    q.mass-=used.mass;q.momentum-=used.momentum;q.energy-=used.energy;
    q.conductive-=used.conductive;q.advective-=used.advective;q.pressureWork-=used.pressureWork;
    q.viscousWork-=used.viscousWork;q.radiation-=used.radiation;
    for(int s=0;s<Ns;++s){q.species[s]-=used.species[s];q.pore[s]-=used.pore[s];q.poreSweep[s]-=used.poreSweep[s];}
    for(int c=0;c<Nc;++c)q.condensed[c]-=used.condensed[c];
    return q;
}
CHMT_HD inline void addIntervalPacket(ExchangePacket& q,const ExchangePacket& p){
    q.mass+=p.mass;q.momentum+=p.momentum;q.energy+=p.energy;
    q.conductive+=p.conductive;q.advective+=p.advective;q.pressureWork+=p.pressureWork;
    q.viscousWork+=p.viscousWork;q.radiation+=p.radiation;
    for(int s=0;s<Ns;++s){q.species[s]+=p.species[s];q.pore[s]+=p.pore[s];q.poreSweep[s]+=p.poreSweep[s];}
    for(int c=0;c<Nc;++c)q.condensed[c]+=p.condensed[c];
}

class IntervalCursor;

struct IntervalRadiationDeviceView {
    const EnergyReal* energy=nullptr;std::size_t faces=0;void* producerStream=nullptr;
};
class IntervalHistory {
    CouplingInterval interval_{};
    std::vector<GasIntervalRecord> records_{};
    bool started_=false;
    std::vector<EnergyReal> externalRadiationEnergy_;
    IntervalRadiationDeviceView deviceRadiation_{};
    std::function<void(std::size_t,GasIntervalRecord&)> payloadReader_;
public:
    bool begin(const CouplingInterval& w,std::string& error){
        interval_=w;records_.clear();externalRadiationEnergy_.clear();deviceRadiation_={};payloadReader_={};started_=true;error.clear();return true;
    }
    void setExternalRadiationEnergy(const std::vector<EnergyReal>& e){externalRadiationEnergy_=e;deviceRadiation_={};}
    const std::vector<EnergyReal>& externalRadiationEnergy()const{return externalRadiationEnergy_;}
    void setExternalRadiationDevice(IntervalRadiationDeviceView value){externalRadiationEnergy_.clear();deviceRadiation_=value;}
    IntervalRadiationDeviceView externalRadiationDevice()const{return deviceRadiation_;}

    const CouplingInterval& interval()const{return interval_;}
    const std::vector<GasIntervalRecord>& records()const{return records_;}
    bool externalPayload()const{return bool(payloadReader_);}
    void setPayloadReader(std::function<void(std::size_t,GasIntervalRecord&)> reader){
        payloadReader_=std::move(reader);
    }
    GasIntervalRecord readRecord(std::size_t index)const{
        auto value=records_.at(index);if(payloadReader_)payloadReader_(index,value);return value;
    }
    std::vector<GasIntervalRecord> releaseRecords(){
        if(payloadReader_)throw std::logic_error("stream external history payloads before releasing their owner");
        return std::move(records_);
    }
    Real end()const{return records_.empty()?interval_.begin:records_.back().end;}
    WindowTime localEnd()const{return records_.empty()?WindowTime{}:records_.back().localEnd;}
    bool complete()const{return started_&&!records_.empty()&&localEnd()==intervalDuration(interval_);}
    bool appendAccepted(const GasIntervalRecord& supplied,std::string& error){
        GasIntervalRecord input=supplied;
        if(input.localBegin<WindowTime{})input.localBegin=windowOffset(interval_.begin,input.begin);
        if(input.actualDt==0)input.actualDt=input.end-input.begin;
        if(input.localEnd<WindowTime{})input.localEnd=supplied.actualDt==0?windowOffset(interval_.begin,input.end):input.localBegin+input.actualDt;
        GasIntervalRecord record=std::move(input);
        if(!records_.empty())record.gasAcceptedWall.shareIdentical(records_.back().gasAcceptedWall);
        records_.push_back(std::move(record));error.clear();return true;
    }
    bool sampleGasDriveLocal(WindowTime time,std::vector<GasPrimitive>& trace,std::vector<PhysicalVec3>& traction,std::string& error)const{
        if(records_.empty())return intervalFailure(error,"gas drive time outside recorded history");
        for(const auto& r:records_)if(time<r.localEnd||(&r==&records_.back()&&time==r.localEnd)){
            const auto value=readRecord(&r-records_.data());trace=value.gasTrace;traction=value.gasTraction;error.clear();return true;}
        return intervalFailure(error,"gas driving history has a gap");
    }
    bool sampleGasDriveLocal(WindowTime time,std::vector<GasPrimitive>& trace,std::vector<GasGradient>& gradient,
        std::vector<PhysicalVec3>& traction,std::string& error)const{
        if(records_.empty())return intervalFailure(error,"gas drive time outside recorded history");
        for(const auto& r:records_)if(time<r.localEnd||(&r==&records_.back()&&time==r.localEnd)){
            const auto value=readRecord(&r-records_.data());trace=value.gasTrace;traction=value.gasTraction;gradient=value.gasGradient;error.clear();return true;}
        return intervalFailure(error,"gas driving history has a gap");
    }
    bool sampleGasDrive(Real time,std::vector<GasPrimitive>& trace,std::vector<PhysicalVec3>& traction,std::string& error)const{return sampleGasDriveLocal(windowOffset(interval_.begin,time),trace,traction,error);}
    bool sampleGasDrive(Real time,std::vector<GasPrimitive>& trace,std::vector<GasGradient>& gradient,std::vector<PhysicalVec3>& traction,std::string& error)const{return sampleGasDriveLocal(windowOffset(interval_.begin,time),trace,gradient,traction,error);}
    IntervalCursor cursor()const;
};

struct IntervalSliceRecordPart {Real fraction=0;bool last=false;};
struct IntervalSliceMetadata {
    std::size_t beginRecord=0,endRecord=0;
    std::vector<IntervalSliceRecordPart> parts;
    Real externalFraction=0;bool externalLast=false;
};

class IntervalCursor {
    const IntervalHistory* history_=nullptr;
    WindowTime time_{};
    std::size_t record_=0;
    std::vector<ExchangePacket> used_{};
    std::vector<EnergyReal> radiationUsed_{},externalRadiationUsed_{};
public:
    explicit IntervalCursor(const IntervalHistory& h):history_(&h){}
    Real time()const{return windowAbsolute(history_->interval().begin,time_);}
    WindowTime localTime()const{return time_;}
    bool complete()const{return history_&&history_->complete()&&time_==history_->localEnd();}
    bool takeThroughLocal(WindowTime target,std::vector<ExchangePacket>& packets,std::vector<EnergyReal>& radiation,std::string& error,IntervalSliceMetadata* metadata=nullptr){
        if(!history_)return intervalFailure(error,"invalid material slice endpoint");
        IntervalCursor candidate=*this;std::vector<ExchangePacket> next;std::vector<EnergyReal> rad;
        const auto& records=history_->records();
        IntervalSliceMetadata selected;selected.beginRecord=candidate.record_;
        while(candidate.time_<target){
            if(candidate.record_>=records.size())return intervalFailure(error,"material slice exceeds gas history");
            const auto r=history_->readRecord(candidate.record_);
            if(candidate.used_.empty())candidate.used_.resize(r.packets.size());
            if(candidate.radiationUsed_.empty())candidate.radiationUsed_.assign(r.radiationEnergy.size(),0);
            if(rad.empty())rad.assign(r.radiationEnergy.size(),0);
            const WindowTime stop=std::min(target,r.localEnd);
            const Real fraction=windowDuration(stop,candidate.time_)/r.actualDt;
            const bool last=stop==r.localEnd;
            if(metadata)selected.parts.push_back({fraction,last});
            for(std::size_t i=0;i<r.packets.size();++i){
                auto part=last?subtractIntervalPacket(r.packets[i],candidate.used_[i]):scaledIntervalPacket(r.packets[i],fraction);
                addIntervalPacket(candidate.used_[i],part);next.push_back(part);
            }
            for(std::size_t f=0;f<r.radiationEnergy.size();++f){
                const EnergyReal part=last?r.radiationEnergy[f]-candidate.radiationUsed_[f]:EnergyReal(fraction)*r.radiationEnergy[f];
                candidate.radiationUsed_[f]+=part;rad[f]+=part;
            }
            candidate.time_=stop;
            if(last){++candidate.record_;candidate.used_.clear();candidate.radiationUsed_.clear();}
        }
        const auto device=history_->externalRadiationDevice();
        if(device.faces){
            if(!metadata||!device.energy)return intervalFailure(error,"device radiation slice requires its material consumer");
            if(rad.empty())rad.assign(device.faces,0);
            if(rad.size()!=device.faces)return intervalFailure(error,"device radiation face layout mismatch");
            selected.externalFraction=windowDuration(target,time_)/windowDuration(intervalDuration(history_->interval()),WindowTime{});
            selected.externalLast=target==history_->localEnd();
        }
        const auto& extra=history_->externalRadiationEnergy();
        if(!extra.empty()){
            if(rad.empty())rad.assign(extra.size(),0);
            if(rad.size()!=extra.size())return intervalFailure(error,"external radiation face layout mismatch");
            if(candidate.externalRadiationUsed_.empty())candidate.externalRadiationUsed_.assign(extra.size(),0);
            const Real fraction=windowDuration(target,time_)/windowDuration(intervalDuration(history_->interval()),WindowTime{});
            if(metadata){selected.externalFraction=fraction;selected.externalLast=target==history_->localEnd();}
            for(std::size_t f=0;f<extra.size();++f){
                const EnergyReal part=target==history_->localEnd()?extra[f]-candidate.externalRadiationUsed_[f]:extra[f]*EnergyReal(fraction);
                candidate.externalRadiationUsed_[f]+=part;rad[f]+=part;
            }
        }
        if(metadata){selected.endRecord=candidate.record_;*metadata=std::move(selected);}
        *this=std::move(candidate);packets=std::move(next);radiation=std::move(rad);error.clear();return true;
    }
    bool takeThrough(Real target,std::vector<ExchangePacket>& packets,std::vector<EnergyReal>& radiation,std::string& error){return takeThroughLocal(windowOffset(history_->interval().begin,target),packets,radiation,error);}
};
inline IntervalCursor IntervalHistory::cursor()const{return IntervalCursor(*this);}

struct IntervalDonorSum {
    using Total=std::conditional_t<std::is_same_v<PhysicalReal,double>,long double,PhysicalReal>;
    Total sum=0,correction=0;
    Total value()const{return sum+correction;}
    void add(Total x){
        const Total next=sum+x;
        if constexpr(sizeof(Total)>sizeof(PhysicalReal))
            correction+=std::fabs(sum)>=std::fabs(x)?(sum-next)+x:(x-next)+sum;
        sum=next;
    }
    void merge(const IntervalDonorSum& other){add(other.value());}
};

}
#endif

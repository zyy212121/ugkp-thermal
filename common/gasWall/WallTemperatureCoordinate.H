#pragma once
#include "WallModelTypes.H"

namespace ugkwp { namespace gaswall { namespace detail {

// theta(y) = slope*y + departure(y), where theta is the offset from wall
// temperature. Taking interval differences in these coordinates retains small
// corrections to a nearly linear thermal profile.
template<class R> struct WallTemperatureCoordinate {
    R slope=0;

    UGKWP_GAS_HD static WallTemperatureCoordinate between(R temperatureOffset,R distance){
        const R gradient=temperatureOffset/distance;
        return {gasFinite(gradient)?gradient:R(0)};
    }
    UGKWP_GAS_HD R offset(R height,R departure) const{
        return std::fma(slope,height,departure);
    }
    UGKWP_GAS_HD R gradient(R length,R departureJump,R temperatureJump) const{
        const R correction=departureJump/length;
        // A small correction is best added directly to the known slope. When
        // the slopes can cancel, divide the fused interval temperature jump.
        return std::fabs(correction)<=R(0.5)*std::fabs(slope)
            ?slope+correction:temperatureJump/length;
    }
    UGKWP_GAS_HD R departure(R height,R temperatureOffset) const{
        return std::fma(-slope,height,temperatureOffset);
    }
};

template<class R,class Workspace,class Team>
UGKWP_GAS_HD inline bool recenterTemperatureDeparture(
    WallTemperatureCoordinate<R>& coordinate,int nodes,Workspace& w,R edgeOffset,
    R tolerance,const Team& team){
    R shift=0;
    const R distance=w.y[nodes-1];
    team.sync();
    if(team.leader()){
        R worst=tolerance;
        for(int i=1;i<nodes-1;++i){
            const R error=std::fabs(w.residual[i][2]);
            if(error>worst){
                worst=error;
                shift=w.state[i][2]/(w.y[i]+distance);
            }
        }
    }
    const R old=coordinate.slope;
    const R next=old+team.broadcast(shift);
    if(old==next||!gasFinite(next)||!gasFinite(std::fma(-next,distance,edgeOffset)))return false;
    coordinate.slope=next;
    for(int i=team.rank();i<nodes;i+=team.size()){
        if(i==nodes-1)w.state[i][2]=coordinate.departure(distance,edgeOffset);
        else w.state[i][2]=std::fma(old-next,w.y[i],w.state[i][2]);
    }
    team.sync();
    return true;
}

// The accepted history and public profile store physical temperature offsets.
// Compute and publish all fluxes in solver coordinates before this conversion.
template<class R,class Workspace,class Team>
UGKWP_GAS_HD inline bool publishTemperatureOffsets(
    WallTemperatureCoordinate<R> coordinate,int nodes,Workspace& w,
    const Team& team,bool leaderPublished){
    if(!team.broadcast(leaderPublished))return false;
    if(coordinate.slope!=0){
        for(int i=team.rank();i<nodes;i+=team.size())
            w.state[i][2]=coordinate.offset(w.y[i],w.state[i][2]);
        team.sync();
    }
    return true;
}
}}}

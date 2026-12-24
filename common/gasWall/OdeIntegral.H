#pragma once
#include "WallLayerTransport.H"

namespace ugkwp { namespace gaswall { namespace detail {

template<class Team,int M,class State> struct OdeColumn {
    using Row=State;
    using Integral=decltype(Row::r);
    static constexpr bool serial=std::is_same<Team,SerialWallTeam>::value;
    static constexpr int capacity=serial?M:(M+wallWarpWidth-1)/wallWarpWidth;
    Row row[capacity];
    int start,span;
    UGKWP_GAS_HD OdeColumn(const Team& team,int n){
        span=capacity==1?1:(n+team.size()-1)/team.size();
        start=team.rank()*span;
    }
    UGKWP_GAS_HD Row& operator[](int i){return row[capacity==1?0:i-start];}
    template<double Row::*Field>
    UGKWP_GAS_HD double left(const Team& team,int i)const{
        if constexpr(serial)return row[i>0?i-1:0].*Field;
        else{
            if(capacity!=1&&i>start)return row[i-start-1].*Field;
            return team.readLane(row[span-1].*Field,team.rank()>0?team.rank()-1:0);
        }
    }
    template<int N,double (Row::*Field)[N]>
    UGKWP_GAS_HD double left(const Team& team,int i,int k)const{
        if constexpr(serial)return (row[i>0?i-1:0].*Field)[k];
        else{
            if(capacity!=1&&i>start)return (row[i-start-1].*Field)[k];
            return team.readLane((row[span-1].*Field)[k],team.rank()>0?team.rank()-1:0);
        }
    }
    UGKWP_GAS_HD Integral integrate(const Team& team,int count){
        for(int j=1;j<span;++j){
            const auto& a=row[j-1].r;
            row[j].r.prepend(a);
        }
        auto& r=row[span-1].r;
        if constexpr(serial)return r;
        else{
            const int groups=(count+span-1)/span;
            auto get=[&](int src){
                return r.get(team,src);
            };
            for(int stride=1;stride<groups;stride*=2){
                const auto a=get(team.rank()<stride?0:team.rank()-stride);
                if(team.rank()>=stride)r.prepend(a);
            }
            if(capacity!=1&&span>1){
                const auto a=get(team.rank()>0?team.rank()-1:0);
                if(team.rank()>0)for(int j=0;j+1<span;++j)row[j].r.prepend(a);
            }
            return get(groups-1);
        }
    }
};

struct OdeStressUpdate {
    double lastDefect=0,lastEstimate=0;
    UGKWP_GAS_HD double advance(double& stress,double estimate,int it){
        const double defect=estimate-stress;
        double weight=0;
        if(it>0&&abs(defect)<abs(lastDefect)){
            const double correction=defect/(lastDefect-defect);
            if(abs(correction)<=1&&estimate+correction*(estimate-lastEstimate)>0)weight=correction;
        }
        stress=estimate+weight*(estimate-lastEstimate);
        lastDefect=defect;lastEstimate=estimate;
        return weight;
    }
};

}}}

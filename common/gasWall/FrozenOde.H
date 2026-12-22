#pragma once
#include "OdeIntegral.H"

namespace ugkwp { namespace gaswall { namespace detail {

struct OdeChanges {
    double m,h,y,dm,dh,dy;
    UGKWP_GAS_HD void prepend(const OdeChanges& a){
        m+=a.m;h+=a.h;y+=a.y;dm+=a.dm;dh+=a.dh;dy+=a.dy;
    }
    template<class Team> UGKWP_GAS_HD OdeChanges get(const Team& team,int src)const{
        return {team.readLane(m,src),team.readLane(h,src),team.readLane(y,src),
                team.readLane(dm,src),team.readLane(dh,src),team.readLane(dy,src)};
    }
};

struct FrozenRow {
    double u,t,y,tx,ty,energy,flux,other,k,work,advect;
    OdeChanges r;
};

template<class R,int M,class T,class Team>
UGKWP_GAS_HD inline bool solveFrozenOde(const WallInput<R,2,T>& src,const WallModelConfig<R>& cfg,
    LayerContext<R,2,false>& original,WallWorkspace<R,2,M>& w,const Team& team,R tolerance,
    R laminarStress,R& norm,int& updates,bool& converged){
    using Row=FrozenRow;
    using Column=OdeColumn<Team,M,Row>;
    if(cfg.model!=BoundaryLayerModel::EquilibriumOde||src.model.mode!=GasMode::MixtureFrozen
        ||src.adiabatic||src.coarseReactionIntegral||!original.trialStorageComplete)return false;
    for(int k=0;k<2;++k)
        if(src.model.thermo.species[k].model!=SpeciesThermoModel::LinearCp)return false;
    auto in=wallComputationInput<double>(src);
    auto c=wallComputationConfig<double>(cfg);
    LayerContext<double,2,false> ctx;
    if(!makeContext(in,c,ctx))return false;
    const double ux=ctx.edgeU[0],uy=ctx.edgeU[1],speed=std::sqrt(ux*ux+uy*uy);
    const double cx=speed>0?ux/speed:0,cy=speed>0?uy/speed:0;
    double stress=original.equilibriumWallStress;
    const int n=c.nodes,j=ctx.independent[0];
    const double edge=in.matching.temperature-in.temperature;
    Column a(team,n);
    const int start=a.start,end=start+a.span;
    for(int i=start;i<end;++i){
        auto& p=a[i];p.u=0;p.t=0;p.y=0;
        if(i<n){
            p.u=i==n-1?speed:(i==0?0:w.state[i][0]*cx+w.state[i][1]*cy);
            p.y=i==n-1?in.matching.massFraction[j]:w.state[i][3];
            p.t=i==n-1?edge:(i==0?in.prescribedTemperatureLow:original.temperatureCoordinate.offset(w.y[i],w.state[i][2]));
        }
    }
    OdeStressUpdate update;
    for(int it=0;it<=c.maxIterations;++it){
        ctx.equilibriumWallStress=stress;ctx.equilibriumWallTraction[0]=cx*stress;ctx.equilibriumWallTraction[1]=cy*stress;
        bool valid=true;
        for(int i=start;i<end;++i){
            auto& p=a[i];
            const double u=a.template left<&Row::u>(team,i),t=a.template left<&Row::t>(team,i),y=a.template left<&Row::y>(team,i);
            p.r={};p.tx=p.ty=p.energy=p.flux=0;
            if(i==0||i>=n)continue;
            double l[6]={u*cx,u*cy,t,y,0,1},r[6]={p.u*cx,p.u*cy,p.t,p.y,0,1};
            const double ya=w.y[i-1],yb=w.y[i],ds=yb-ya;
            LayerPoint<double,2> lo,hi;
            LayerFlux<double,2> f;BinaryLayerMobility<double> mobility{};
            if(!pointState<true>(in,c,ctx,l,lo,false,ya)||!pointState<true>(in,c,ctx,r,hi,false,yb)
                ||!applyEquilibriumViscosity(in,c,ctx,ya,lo)||!applyEquilibriumViscosity(in,c,ctx,yb,hi)
                ||!layerFlux<true>(in,c,ctx,lo,hi,ds,f,ya,yb,false,&mobility)){valid=false;continue;}
            p.tx=f.momentum[0];p.ty=f.momentum[1];p.energy=f.energy;p.flux=f.species[j];p.other=f.species[1-j];
            p.k=f.conductivity;p.work=f.stressWork;p.advect=f.advectiveEnergy;
            if(!(mobility.momentum>0&&p.k>0&&mobility.species>0&&ds>0&&gasFinite(p.tx)&&gasFinite(p.ty)
                &&gasFinite(p.energy)&&gasFinite(p.flux)&&gasFinite(p.other))){valid=false;continue;}
            const double m=ds/mobility.momentum,h=ds/p.k,d=ds/mobility.species;
            p.r={m,h,d,m*(p.tx*cx+p.ty*cy),h*p.energy,d*p.flux};
        }
        if(!team.all(valid))return false;
        double base=a[start].y;
        if constexpr(!Column::serial)base=team.readLane(base,0);
        double mass[2];mass[j]=base;mass[1-j]=1-base;
        const double slope=in.suctionReference?suctionResponse<false>(in,ctx,mass):0;
        const double imposed=wallSpeciesBoundaryFlux(in,slope,j,base);
        const double mx=max(ctx.scale[0],stress),my=max(ctx.scale[1],stress);
        double local=0;
        for(int i=start;i<end;++i){
            auto& p=a[i];
            const double tx=a.template left<&Row::tx>(team,i),ty=a.template left<&Row::ty>(team,i);
            const double h=a.template left<&Row::energy>(team,i),g=a.template left<&Row::flux>(team,i);
            if(i==0||i>=n)continue;
            local=max(local,abs(p.flux-(i==1?imposed:g))/ctx.scale[3]);
            if(i==n-1&&in.suctionCapacity)local=max(local,abs(p.flux-imposed));
            if(i==1&&c.equilibriumKappa!=0){
                const double measured=std::hypot(p.tx,p.ty);
                const double scale=max(double(laminarStress),max(measured,stress));
                double d=abs(measured-stress);
                if(c.localStressCorrection&&ctx.mass!=0)d=max(d,std::hypot(p.tx+cx*stress,p.ty+cy*stress));
                local=max(local,scale>0?d/scale:d);
            }
            if(i>1){
                local=max(local,abs(p.tx-tx)/mx);local=max(local,abs(p.ty-ty)/my);
                local=max(local,abs(p.energy-h)/ctx.scale[2]);
            }
        }
        converged=team.all(local<=tolerance);
        if(converged||it==c.maxIterations){
            for(int i=start;i<end&&i<n;++i){
                const auto& p=a[i];
                valid=valid&&gasFinite(R(p.t))&&gasFinite(R(p.u));
                if(i>0)valid=valid&&gasFinite(R(p.tx))&&gasFinite(R(p.ty))&&gasFinite(R(p.energy))
                    &&gasFinite(R(p.flux))&&gasFinite(R(p.other))&&gasFinite(R(p.k))&&R(p.k)>0
                    &&gasFinite(R(p.work))&&gasFinite(R(p.advect));
            }
            if(!team.all(valid&&gasFinite(R(local))&&gasFinite(R(stress))))return false;
            norm=team.maximum(R(local));updates=it;
            original.equilibriumWallStress=R(stress);
            original.equilibriumWallTraction[0]=R(cx*stress);
            original.equilibriumWallTraction[1]=R(cy*stress);
            original.temperatureCoordinate={};
            for(int i=start;i<end&&i<n;++i){
                const auto& p=a[i];
                w.state[i][0]=R(cx*p.u);w.state[i][1]=R(cy*p.u);w.state[i][2]=R(p.t);
                w.state[i][3]=R(p.y);w.state[i][4]=0;w.state[i][5]=1;
                if(i>0){
                    LayerFlux<R,2> f;
                    f.momentum[0]=R(p.tx);f.momentum[1]=R(p.ty);f.energy=R(p.energy);
                    f.energyLow=R(p.energy-double(f.energy));
                    f.species[j]=R(p.flux);f.species[1-j]=R(p.other);f.conductivity=R(p.k);
                    f.advectiveEnergy=R(p.advect);f.stressWork=R(p.work);
                    storeIntervalFlux(f,w.upper[i-1]);
                }
            }
            team.sync();
            return true;
        }
        const auto sum=a.integrate(team,n);
        if(!(sum.m>0&&sum.h>0&&sum.y>0&&sum.y*slope<1&&abs(ctx.mass)*max(sum.m,sum.y)<1))return false;
        const double estimate=-sum.dm/sum.m;
        const double heat=sum.dh/sum.h;
        const double change=(sum.y*imposed-sum.dy)/(1-sum.y*slope);
        const double g=imposed+slope*change;
        if(!(estimate>=0&&gasFinite(estimate)&&gasFinite(heat)&&gasFinite(g)))return false;
        for(int i=start;i<end&&i<n-1;++i){
            auto& p=a[i];const auto& z=p.r;
            p.u+=z.dm+z.m*estimate;p.t+=z.dh-z.h*heat;p.y+=change+z.dy-z.y*g;
            valid=valid&&p.y>=0&&p.y<=1&&p.t+in.temperature>0&&gasFinite(p.t)&&gasFinite(p.u);
        }
        if(!team.all(valid))return false;
        update.advance(stress,estimate,it);
        updates=it+1;
    }
    return false;
}

}}}

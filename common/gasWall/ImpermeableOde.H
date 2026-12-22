#pragma once
#include "OdeIntegral.H"

namespace ugkwp { namespace gaswall { namespace detail {

struct OdeResistance {
    double momentum,thermal,work;
    UGKWP_GAS_HD void prepend(OdeResistance other){
        work+=other.work+other.momentum*thermal;
        momentum+=other.momentum;
        thermal+=other.thermal;
    }
    template<class Team> UGKWP_GAS_HD OdeResistance get(const Team& team,int src)const{
        return {team.readLane(momentum,src),team.readLane(thermal,src),team.readLane(work,src)};
    }
};

struct ImpermeableRow {
    double prev,x,t,mu,mobility,tx,ty,heat,stressWork,k;
    OdeResistance r;
};

template<class R,int M,class T,class Team>
UGKWP_GAS_HD inline bool solveImpermeableOde(const WallInput<R,1,T>& in,const WallModelConfig<R>& c,
    LayerContext<R,1,false>& ctx,WallWorkspace<R,1,M>& w,const Team& team,R tolerance,
    R laminarStress,R& norm,int& updates,bool& converged){
    using Column=OdeColumn<Team,M,ImpermeableRow>;
    using Row=typename Column::Row;
    const auto& sp=in.model.thermo.species[0];
    const auto* cpdata=in.model.thermo.coefficients+sp.coefficientOffset;
    if(c.model!=BoundaryLayerModel::EquilibriumOde||in.model.mode!=GasMode::SingleLegacy||
       ctx.mass!=0||in.suctionReference||
       sp.model!=SpeciesThermoModel::LinearCp||cpdata[1]!=0)return false;
    const int n=c.nodes;
    Column a(team,n);
    const int start=a.start,end=start+a.span;
    const double cp=cpdata[0],yGas[1]={1};
    const double prandtl=molecularPrandtl<1>(in.model.molecularViscosity,double(in.model.molecularPrandtl),yGas);
    const double ux=ctx.edgeU[0],uy=ctx.edgeU[1],speed2=ux*ux+uy*uy,speed=std::sqrt(speed2);
    const double edge=double(in.matching.temperature)-in.temperature;
    const double gasR=universalGasConstant<double>()/sp.molarMass;
    double stress=ctx.equilibriumWallStress;
    OdeStressUpdate update;
    for(int i=start;i<end;++i){
        auto& p=a[i];
        p.prev=0;p.x=0;
        p.t=i<n?ctx.temperatureCoordinate.offset(w.y[i],w.state[i][2]):0;
        if(i==n-1)p.t=edge;
        if(i==0&&!in.adiabatic)p.t=in.prescribedTemperatureLow;
    }
    for(int it=0;;++it){
        bool valid=true;
        for(int i=start;i<end;++i){
            auto& p=a[i];
            const double temperature=in.temperature+p.t;
            const double mu=molecularViscosity<1>(in.model.molecularViscosity,double(in.model.viscosity),temperature,yGas);
            const double rho=double(in.pressure)/(gasR*temperature);
            const double eddy=equilibriumDynamicViscosity(rho,stress,i<n?double(w.y[i]):0.,
                mu,double(c.equilibriumKappa),double(c.equilibriumAPlus));
            p.mu=mu+eddy;
            p.mobility=(in.model.molecularPrandtl>0?mu/prandtl:double(in.model.conductivity)/cp)+eddy/c.turbulentPrandtl;
            valid=valid&&(i>=n||(temperature>0&&p.mu>0&&p.mobility>0&&gasFinite(p.mu)&&gasFinite(p.mobility)));
        }
        if(!team.all(valid))return false;
        for(int i=start;i<end;++i){
            auto& p=a[i];const int l=i>0?i-1:0;
            const double ml=a.template left<&Row::mu>(team,i),bl=a.template left<&Row::mobility>(team,i);
            const double xl=a.template left<&Row::x>(team,i),tl=a.template left<&Row::t>(team,i);
            p.r={};p.tx=0;p.ty=0;p.heat=0;p.k=0;p.stressWork=0;
            if(i==0||i>=n)continue;
            const double dy=double(w.y[i])-w.y[l];
            if(!(dy>0)){valid=false;continue;}
            const double mu=transportConductance(ml,p.mu),k=cp*transportConductance(bl,p.mobility);
            const double weight=thermalWorkVelocityWeight(ml,p.mu,bl,p.mobility);
            if(!(mu>0&&k>0&&gasFinite(weight))){valid=false;continue;}
            const double rm=dy/mu,rt=dy/k;
            p.r={rm,rt,rt*rm*weight};
            const double x=xl*ux,y=xl*uy,dx=p.x*ux-x,dyVelocity=p.x*uy-y;
            p.tx=mu*dx/dy;p.ty=mu*dyVelocity/dy;
            p.stressWork=-p.tx*(x+weight*dx)-p.ty*(y+weight*dyVelocity);
            p.k=k;
            p.heat=std::fma(-k,(p.t-tl)/dy,p.stressWork);
        }
        if(it==0&&!team.all(valid))return false;
        if(it>0){
            double local=0;

            for(int i=start;i<end;++i){
                auto& p=a[i];
                const double tx=a.template left<&Row::tx>(team,i),ty=a.template left<&Row::ty>(team,i);
                const double q=a.template left<&Row::heat>(team,i);
                if(i==0||i>=n)continue;
                valid=valid&&gasFinite(p.tx)&&gasFinite(p.ty)&&gasFinite(p.heat);
                if(i==1){
                    const double measured=std::sqrt(p.tx*p.tx+p.ty*p.ty);
                    const double scale=max(double(laminarStress),max(stress,measured));
                    if(c.equilibriumKappa!=0&&scale>0)local=max(local,abs(measured-stress)/scale);
                    if(in.adiabatic)local=max(local,abs(p.heat)/ctx.scale[2]);
                }else{
                    local=max(local,abs(p.tx-tx)/max(double(ctx.scale[0]),stress));
                    local=max(local,abs(p.ty-ty)/max(double(ctx.scale[1]),stress));
                    local=max(local,abs(p.heat-q)/ctx.scale[2]);
                }
            }
            converged=team.all(valid&&local<=tolerance);
            if(converged||it>=c.maxIterations){
                for(int i=start;i<end&&i<n;++i){
                    const auto& p=a[i];
                    valid=valid&&gasFinite(R(p.t))&&gasFinite(R(p.heat))&&gasFinite(R(p.stressWork))
                        &&gasFinite(R(p.tx))&&gasFinite(R(p.ty))&&gasFinite(R(p.k));
                }
                if(!team.all(valid&&gasFinite(R(local))))return false;
                norm=team.maximum(R(local));updates=it;
                ctx.equilibriumWallStress=R(stress);
                ctx.temperatureCoordinate={};
                for(int i=start;i<end&&i<n;++i){
                    auto& p=a[i];
                    w.state[i][0]=R(p.x*ux);w.state[i][1]=R(p.x*uy);
                    w.state[i][2]=R(p.t);w.state[i][3]=0;w.state[i][4]=1;
                    if(i>0){
                        LayerFlux<R,1> flux;
                        flux.momentum[0]=R(-p.tx);flux.momentum[1]=R(-p.ty);
                        flux.energy=R(p.heat);flux.stressWork=R(p.stressWork);flux.conductivity=R(p.k);
                        storeIntervalFlux(flux,w.upper[i-1]);
                    }
                }
                team.sync();
                return true;
            }
        }
        const auto sum=a.integrate(team,n);
        if(!(sum.momentum>0&&sum.thermal>0&&gasFinite(sum.work)))return false;
        const double scale=speed2/(sum.momentum*sum.momentum);
        const double q=in.adiabatic?0:(in.prescribedTemperatureLow-edge-scale*sum.work)/sum.thermal;
        const double wall=in.adiabatic?edge+scale*sum.work:double(in.prescribedTemperatureLow);
        const double weight=update.advance(stress,speed/sum.momentum,it);
        for(int i=start;i<end;++i){
            auto& p=a[i];
            p.x=i==n-1?1:p.r.momentum/sum.momentum;
            const double next=i==n-1?edge:wall-q*p.r.thermal-scale*p.r.work;
            p.t=weight==0?next:next+weight*(next-p.prev);
            p.prev=next;
        }
    }
}

}}}

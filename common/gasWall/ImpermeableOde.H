#pragma once
#include "WallLayerTransport.H"

namespace ugkwp { namespace gaswall { namespace detail {

struct OdeResistance {
    double momentum,thermal,work;
    UGKWP_GAS_HD void prepend(double a,double b,double h){
        work+=h+a*thermal;
        momentum+=a;
        thermal+=b;
    }
};

template<class Team,int M> struct OdeColumn {
    static constexpr bool serial=std::is_same<Team,SerialWallTeam>::value;
    static constexpr int capacity=serial?M:(M+wallWarpWidth-1)/wallWarpWidth;
    struct Row {
        double prev,x,t,mu,mobility,tx,ty,heat,stressWork,k;
        OdeResistance r;
    };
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
    UGKWP_GAS_HD OdeResistance integrate(const Team& team,int count){
        for(int j=1;j<span;++j){
            const auto& a=row[j-1].r;
            row[j].r.prepend(a.momentum,a.thermal,a.work);
        }
        auto& r=row[span-1].r;
        if constexpr(serial)return r;
        else{
            const int groups=(count+span-1)/span;
            auto get=[&](int src){
                return OdeResistance{team.readLane(r.momentum,src),team.readLane(r.thermal,src),team.readLane(r.work,src)};
            };
            for(int stride=1;stride<groups;stride*=2){
                const auto a=get(team.rank()<stride?0:team.rank()-stride);
                if(team.rank()>=stride)r.prepend(a.momentum,a.thermal,a.work);
            }
            if(capacity!=1&&span>1){
                const auto a=get(team.rank()>0?team.rank()-1:0);
                if(team.rank()>0)for(int j=0;j+1<span;++j)row[j].r.prepend(a.momentum,a.thermal,a.work);
            }
            return get(groups-1);
        }
    }
};

template<class R,int M,class T,class Team>
UGKWP_GAS_HD inline bool solveImpermeableOde(const WallInput<R,1,T>& in,const WallModelConfig<R>& c,
    LayerContext<R,1,false>& ctx,WallWorkspace<R,1,M>& w,const Team& team,R tolerance,
    R laminarStress,R& norm,int& updates,bool& converged){
    using Column=OdeColumn<Team,M>;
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
    double lastDefect=0,lastEstimate=0;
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
        const double estimate=speed/sum.momentum,defect=estimate-stress;
        double weight=0;
        if(it>0&&abs(defect)<abs(lastDefect)){
            const double correction=defect/(lastDefect-defect);
            if(abs(correction)<=1&&estimate+correction*(estimate-lastEstimate)>0)weight=correction;
        }
        stress=estimate+weight*(estimate-lastEstimate);
        lastDefect=defect;lastEstimate=estimate;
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

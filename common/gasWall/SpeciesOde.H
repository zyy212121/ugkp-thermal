#pragma once
#include "OdeIntegral.H"

namespace ugkwp { namespace gaswall { namespace detail {

// An interval carries its resistance, integrated source S and an
// integral of (F - cumulative S)/mobility. On appending a segment, all
// its flux targets shift by the upstream source. This associative scan
// avoids a serial pass along the wall, even for a reacting mixture.
template<int K> struct OdeChanges {
    double m,h,y,dm,dh;
    double dy[K],source[K];
    UGKWP_GAS_HD void prepend(const OdeChanges& a){
        for(int j=0;j<K;++j){
            dy[j]+=a.dy[j]-y*a.source[j];
            source[j]+=a.source[j];
        }
        m+=a.m;h+=a.h;y+=a.y;dm+=a.dm;dh+=a.dh;
    }
    template<class Team> UGKWP_GAS_HD OdeChanges get(const Team& team,int src)const{
        OdeChanges b{};
        b.m=team.readLane(m,src);b.h=team.readLane(h,src);b.y=team.readLane(y,src);
        b.dm=team.readLane(dm,src);b.dh=team.readLane(dh,src);
        for(int j=0;j<K;++j){
            b.dy[j]=team.readLane(dy[j],src);
            b.source[j]=team.readLane(source[j],src);
        }
        return b;
    }
};

template<int N> struct SpeciesRow {
    double u,t,tx,ty,energy,k,work,advect;
    double y[N-1],flux[N];
    OdeChanges<N-1> r;
};

// Use the binary analytic mobility when available. For N>2 solve the
// same N-1 equations by preconditioned flux integration. The full block
// Newton solver remains available for strong throughflow, stiff kinetics
// and unsupported thermodynamic inputs. Block refinement retains its last admissible iterate.
template<class R,int N,int M,class T,class Team>
UGKWP_GAS_HD inline bool solveSpeciesOde(const WallInput<R,N,T>& src,const WallModelConfig<R>& cfg,
    LayerContext<R,N,false>& original,WallWorkspace<R,N,M>& w,const Team& team,R tolerance,
    R laminarStress,R& norm,int& updates,bool& converged){
    static_assert(N>1);
    using Row=SpeciesRow<N>;
    using Column=OdeColumn<Team,M,Row>;
    constexpr int K=N-1;
    const bool reacting=src.model.mode==GasMode::MixtureChemistry;
    if(cfg.model!=BoundaryLayerModel::EquilibriumOde||(!reacting&&src.model.mode!=GasMode::MixtureFrozen)
        ||src.adiabatic||!original.trialStorageComplete)return false;
    for(int k=0;k<N;++k)
        if(src.model.thermo.species[k].model!=SpeciesThermoModel::LinearCp)return false;
    auto in=wallComputationInput<double>(src);
    auto c=wallComputationConfig<double>(cfg);
    LayerContext<double,N,false> ctx;
    if(!makeContext(in,c,ctx))return false;
    const double ux=ctx.edgeU[0],uy=ctx.edgeU[1],speed=std::sqrt(ux*ux+uy*uy);
    const double cx=speed>0?ux/speed:0,cy=speed>0?uy/speed:0;
    double stress=original.equilibriumWallStress;
    const int n=c.nodes;
    const double edge=in.matching.temperature-in.temperature;
    Column a(team,n);
    const int start=a.start,end=start+a.span;
    for(int i=start;i<end;++i){
        auto& p=a[i];p.u=0;p.t=0;
        for(int j=0;j<K;++j)p.y[j]=0;
        if(i<n){
            p.u=i==n-1?speed:(i==0?0:w.state[i][0]*cx+w.state[i][1]*cy);
            for(int j=0;j<K;++j)p.y[j]=i==n-1?in.matching.massFraction[ctx.independent[j]]:w.state[i][3+j];
            p.t=i==n-1?edge:(i==0?in.prescribedTemperatureLow:original.temperatureCoordinate.offset(w.y[i],w.state[i][2]));
        }
    }
    OdeStressUpdate update;
    bool block=false;
    double previous=std::numeric_limits<double>::infinity(),older=previous;
    for(int it=0;it<=c.maxIterations;++it){
        ctx.equilibriumWallStress=stress;ctx.equilibriumWallTraction[0]=cx*stress;ctx.equilibriumWallTraction[1]=cy*stress;
        bool valid=true;
        double dependentIntegral=0;
        for(int i=start;i<end;++i){
            auto& p=a[i];
            const double u=a.template left<&Row::u>(team,i),t=a.template left<&Row::t>(team,i);
            double l[N+4],r[N+4];
            l[0]=u*cx;l[1]=u*cy;l[2]=t;l[N+2]=0;l[N+3]=1;
            r[0]=p.u*cx;r[1]=p.u*cy;r[2]=p.t;r[N+2]=0;r[N+3]=1;
            for(int j=0;j<K;++j){l[3+j]=a.template left<K,&Row::y>(team,i,j);r[3+j]=p.y[j];}
            p.r={};p.tx=p.ty=p.energy=0;
            for(int s=0;s<N;++s)p.flux[s]=0;
            if(i==0||i>=n)continue;
            const double ya=w.y[i-1],yb=w.y[i],ds=yb-ya;
            LayerPoint<double,N> lo,hi;
            LayerFlux<double,N> f;IntervalMobility<double> mobility{};
            if(!pointState<true>(in,c,ctx,l,lo,false,ya)||!pointState<true>(in,c,ctx,r,hi,false,yb)
                ||!applyEquilibriumViscosity(in,c,ctx,ya,lo)||!applyEquilibriumViscosity(in,c,ctx,yb,hi)
                ||!layerFlux<true>(in,c,ctx,lo,hi,ds,f,ya,yb,false,&mobility)
                ||(reacting&&!pointReaction(in,lo))){valid=false;continue;}
            p.tx=f.momentum[0];p.ty=f.momentum[1];p.energy=f.energy;
            p.k=f.conductivity;p.work=f.stressWork;p.advect=f.advectiveEnergy;
            if(!(mobility.momentum>0&&p.k>0&&mobility.species>0&&ds>0&&gasFinite(p.tx)&&gasFinite(p.ty)
                &&gasFinite(p.energy))){valid=false;continue;}
            const double m=ds/mobility.momentum,h=ds/p.k,d=ds/mobility.species;
            p.r.m=m;p.r.h=h;p.r.y=d;p.r.dm=m*(p.tx*cx+p.ty*cy);p.r.dh=h*p.energy;
            const double volume=(yb-(i>1?w.y[i-2]:0))*.5;
            if(reacting)dependentIntegral+=volume*lo.source[ctx.dependent];
            for(int s=0;s<N;++s){
                p.flux[s]=f.species[s];
                valid=valid&&gasFinite(f.species[s]);
            }
            for(int j=0;j<K;++j){
                const int s=ctx.independent[j];
                p.r.source[j]=reacting?volume*lo.source[s]:0;
                p.r.dy[j]=d*(p.flux[s]-p.r.source[j]);
            }
        }
        if(!team.all(valid))return false;
        double mass[N],imposed[K];
        mass[ctx.dependent]=1;
        for(int j=0;j<K;++j){
            const int s=ctx.independent[j];
            mass[s]=a[start].y[j];
            if constexpr(!Column::serial)mass[s]=team.readLane(mass[s],0);
            mass[ctx.dependent]-=mass[s];
        }
        const double slope=in.suctionReference?suctionResponse<false>(in,ctx,mass):0;
        for(int j=0;j<K;++j){
            const int s=ctx.independent[j];
            imposed[j]=wallSpeciesBoundaryFlux(in,slope,s,mass[s]);
        }
        const double mx=max(ctx.scale[0],stress),my=max(ctx.scale[1],stress);
        if(reacting&&team.leader())for(int j=0;j<N+4;++j)w.delta[n-1][j]=0;
        double local=0;
        for(int i=start;i<end;++i){
            auto& p=a[i];
            const double tx=a.template left<&Row::tx>(team,i),ty=a.template left<&Row::ty>(team,i);
            const double h=a.template left<&Row::energy>(team,i);
            for(int j=0;j<K;++j){
                const int s=ctx.independent[j];
                const double g=a.template left<N,&Row::flux>(team,i,s);
                if(i>0&&i<n){
                    const double delta=p.flux[s]-(i==1?imposed[j]:g)-p.r.source[j];
                    local=max(local,abs(delta)/ctx.scale[3+j]);
                    if(reacting)w.delta[i-1][3+j]=R(-delta/ctx.scale[3+j]);
                }
            }
            if(i==0||i>=n)continue;
            if(reacting){
                w.delta[i-1][0]=i>1?R((tx-p.tx)/mx):R(0);
                w.delta[i-1][1]=i>1?R((ty-p.ty)/my):R(0);
                w.delta[i-1][2]=i>1?R((h-p.energy)/ctx.scale[2]):R(0);
                w.delta[i-1][N+2]=w.delta[i-1][N+3]=0;
            }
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
        // The last face must also close the integrated balance. This
        // prevents cancellation of opposite layer residuals or a sum of
        // locally small but systematically biased errors.
        const auto sum=a.integrate(team,n);
        if(start<n&&end>=n){
            double rest=0;
            for(int j=0;j<K;++j){
                const double d=a[n-1].flux[ctx.independent[j]]-imposed[j]-sum.source[j];
                local=max(local,abs(d));rest-=d;
            }
            local=max(local,abs(rest));
        }
        if(!team.all(gasFinite(R(local))))return false;
        const double defect=team.maximum(R(local));
        double error=defect;
        converged=team.all(local<=tolerance);
        if(reacting&&(converged||it==c.maxIterations)){
            // The reaction at the matching node is the only missing
            // half-volume. Add it once to both flux and source before
            // rounding. Test the actual exported N balances as well as
            // the internal N-1 equations, including the dependent species.
            const double dependent=team.sum(dependentIntegral);
            R published=0;
            if(start<n&&end>=n){
                LayerPoint<double,N> match;
                double state[N+4]{};
                state[0]=ux;state[1]=uy;state[2]=edge;state[N+3]=1;
                for(int j=0;j<K;++j)state[3+j]=in.matching.massFraction[ctx.independent[j]];
                valid=pointState<true>(in,c,ctx,state,match,false,double(w.y[n-1]))&&pointReaction(in,match);
                const double width=(double(w.y[n-1])-double(w.y[n-2]))*.5;
                R imposedFlux[N];
                if(src.suctionReference){
                    R fractions[N];
                    for(int s=0;s<N;++s)fractions[s]=R(mass[s]);
                    wallSuctionFluxes(src,original,fractions,imposedFlux);
                }else for(int s=0;s<N;++s)imposedFlux[s]=src.massFlux[s];
                const auto store=[&](int s,double integral){
                    const double terminal=width*match.source[s];
                    const R reaction=R(integral+terminal);
                    const R flux=R(a[n-1].flux[s]+terminal);
                    const R balance=flux-imposedFlux[s]-reaction;
                    valid=valid&&gasFinite(balance);
                    published=max(published,abs(balance));
                    w.residual[0][s]=reaction;
                    w.residual[1][s]=flux;
                };
                store(ctx.dependent,dependent);
                for(int j=0;j<K;++j)store(ctx.independent[j],sum.source[j]);
            }
            if(!team.all(valid))return false;
            published=team.maximum(published);
            error=max(error,double(published));
            converged=converged&&published<=cfg.absoluteTolerance+cfg.relativeTolerance;
        }
        if(converged||it==c.maxIterations){
            for(int i=start;i<end&&i<n;++i){
                const auto& p=a[i];
                valid=valid&&gasFinite(R(p.t))&&gasFinite(R(p.u));
                if(i>0)valid=valid&&gasFinite(R(p.tx))&&gasFinite(R(p.ty))&&gasFinite(R(p.energy))
                    &&gasFinite(R(p.k))&&R(p.k)>0&&gasFinite(R(p.work))&&gasFinite(R(p.advect));
                if(i>0)for(int s=0;s<N;++s)valid=valid&&gasFinite(R(p.flux[s]));
            }
            if(!team.all(valid&&gasFinite(R(local))&&gasFinite(R(stress))))return false;
            norm=R(error);updates=it;
            original.equilibriumWallStress=R(stress);
            original.equilibriumWallTraction[0]=R(cx*stress);
            original.equilibriumWallTraction[1]=R(cy*stress);
            original.temperatureCoordinate={};
            for(int i=start;i<end&&i<n;++i){
                const auto& p=a[i];
                w.state[i][0]=R(cx*p.u);w.state[i][1]=R(cy*p.u);w.state[i][2]=R(p.t);
                for(int j=0;j<K;++j)w.state[i][3+j]=R(p.y[j]);
                w.state[i][N+2]=0;w.state[i][N+3]=1;
                if(i>0){
                    LayerFlux<R,N> f;
                    f.momentum[0]=R(p.tx);f.momentum[1]=R(p.ty);f.energy=R(p.energy);
                    f.energyLow=R(p.energy-double(f.energy));
                    for(int s=0;s<N;++s)f.species[s]=R(p.flux[s]);
                    f.conductivity=R(p.k);
                    f.advectiveEnergy=R(p.advect);f.stressWork=R(p.work);
                    storeIntervalFlux(f,w.upper[i-1]);
                }
            }
            team.sync();
            return true;
        }
        // For stiff mixtures switch to the block solve on stagnation,
        // or at mid-budget unless the next Picard step predicts convergence.
        // The block update uses the preceding stress. One temporary
        // increase while the stress catches up is not a stalled solve.
        // Judge progress on the unrounded defect; the final balance
        // can remain on a one-ulp plateau across several updates.
        const bool slow=2*(it+1)>=c.maxIterations&&defect*defect>previous*tolerance;
        if(!reacting&&N>2&&(defect>=previous||slow))return false;
        const bool hadBlockStep=block;
        if(reacting&&(defect>=previous||slow)){
            if(block&&defect>=previous&&previous>=older)return false;
            block=true;
        }
        // Picard and Newton have different stress lags. Never count
        // the last Picard increase as a failed Newton step.
        older=hadBlockStep?previous:std::numeric_limits<double>::infinity();
        previous=defect;
        if(!(sum.m>0&&sum.h>0&&sum.y>0&&sum.y*slope<1&&abs(ctx.mass)*max(sum.m,sum.y)<1))return false;
        const double estimate=-sum.dm/sum.m;
        const double heat=sum.dh/sum.h;
        if(!(estimate>=0&&gasFinite(estimate)&&gasFinite(heat)))return false;
        double change[K],g[K];
        for(int j=0;j<K;++j){
            change[j]=(sum.y*imposed[j]-sum.dy[j])/(1-sum.y*slope);
            g[j]=imposed[j]+slope*change[j];
        }
        if(reacting&&!block){
            bool feasible=true;
            for(int i=start;i<end&&i<n-1;++i){
                const auto& p=a[i];
                double total=0;
                for(int j=0;j<K;++j){
                    const double next=p.y[j]+(change[j]+p.r.dy[j]-p.r.y*g[j]);
                    feasible=feasible&&next>=0;total+=next;
                }
                feasible=feasible&&total<=1;
            }
            block=!team.all(feasible);
        }
        if(block){
            // Stiff chemistry can violate the simplex with a Picard step.
            // Reuse the existing warp block solve as a preconditioner.
            // Difference the Jacobian against its own rounded baseline,
            // but drive it with the defect of the unrounded column.
            auto jac=original;
            jac.equilibriumWallStress=R(stress);
            jac.equilibriumWallTraction[0]=R(cx*stress);
            jac.equilibriumWallTraction[1]=R(cy*stress);
            jac.scale[0]=R(mx);jac.scale[1]=R(my);
            for(int i=start;i<end&&i<n;++i){
                const auto& p=a[i];
                w.state[i][0]=R(cx*p.u);w.state[i][1]=R(cy*p.u);
                w.state[i][2]=jac.temperatureCoordinate.departure(w.y[i],R(p.t));
                for(int j=0;j<K;++j)w.state[i][3+j]=R(p.y[j]);
            }
            team.sync();
            auto trial=src;trial.diagnostics=nullptr;trial.model.thermo.diagnostics=nullptr;
            R baseline;
            const bool share=n<team.size();
            if(!allResidual(trial,cfg,jac,w.state,w.y,w.residual,baseline,team,
                static_cast<const WallInput<R,N,T>*>(nullptr),nullptr,true,share?w.upper:nullptr)
                ||!newtonStep(trial,cfg,jac,w,team,share,true))return false;
        }
        for(int i=start;i<end&&i<n-1;++i){
            auto& p=a[i];const auto& z=p.r;
            p.u+=block?cx*w.delta[i][0]+cy*w.delta[i][1]:z.dm+z.m*estimate;
            p.t+=block?w.delta[i][2]:z.dh-z.h*heat;
            double total=0;
            for(int j=0;j<K;++j){
                p.y[j]+=block?w.delta[i][3+j]:change[j]+z.dy[j]-z.y*g[j];
                valid=valid&&p.y[j]>=0;
                total+=p.y[j];
            }
            valid=valid&&total<=1&&p.t+in.temperature>0&&gasFinite(p.t)&&gasFinite(p.u);
        }
        if(!team.all(valid))return false;
        update.advance(stress,estimate,it);
        updates=it+1;
    }
    return false;
}

}}}

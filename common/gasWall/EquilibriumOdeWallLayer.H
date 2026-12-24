#pragma once
#include "ImpermeableOde.H"
#include "SpeciesOde.H"

namespace ugkwp { namespace gaswall {

template<class R,int N,int M,class TableReal,class Team=detail::SerialWallTeam>
UGKWP_GAS_HD inline bool evaluateEquilibriumOdeWallLayerImpl(
 const WallInput<R,N,TableReal>& originalInput,const WallModelConfig<R>& controls,
 WallWorkspace<R,N,M>& w,WallOutput<R,N>& output,WallStatus& status,
 const Team& team=Team{},const R* accepted=nullptr,R acceptedStress=0){
    using namespace detail;
    auto c=controls;c.enableSst=false;
    auto in=originalInput;in.model.thermo.diagnostics=in.diagnostics;
    in.integrateOwnerKSource=false;in.volumeSstClosure=false;
    if(!prepareReactingWallInput<M>(in,c,status,team))return false;
    const bool parameters=gasFinite(c.equilibriumKappa)&&c.equilibriumKappa>=0
        &&gasFinite(c.equilibriumAPlus)&&c.equilibriumAPlus>0
        &&wallMolecularViscosity(in,in.matching.temperature,in.matching.massFraction)>0&&in.matchingDistance>0
        &&c.maxIterations>0&&c.relativeTolerance>=0&&c.absoluteTolerance>=0;
    if(!team.all(parameters)){
        if(team.leader())fail(status,WallCode::InvalidInput);
        return false;
    }
    LayerContext<R,N,false> ctx;
    if(!team.all(makeContext(in,c,ctx))){
        if(team.leader())fail(status,WallCode::InvalidThermodynamics);
        return false;
    }
    const R molecularMomentumScale[2]={ctx.scale[0],ctx.scale[1]};
    const R speed=std::sqrt(ctx.edgeU[0]*ctx.edgeU[0]+ctx.edgeU[1]*ctx.edgeU[1]);
    const R laminarStress=wallMolecularViscosity(in,in.matching.temperature,in.matching.massFraction)*speed/in.matchingDistance;
    ctx.equilibriumWallStress=accepted?acceptedStress:laminarStress;
    if(accepted&&ctx.mass==0&&acceptedStress>0&&c.equilibriumKappa>0){
        const R* edge=accepted+(c.nodes-1)*(N+4);
        const R x=edge[0]-accepted[0],y=edge[1]-accepted[1];
        const R oldSpeed=std::sqrt(x*x+y*y);
        if(oldSpeed>0){
            const R ratio=speed/oldSpeed;
            const R linear=acceptedStress*ratio;
            const R predicted=linear+(ratio-R(1))*max(R(0),linear-laminarStress);
            const R edgeDensity=ctx.scale[N+3];
            if(gasFinite(predicted)&&predicted>=0&&predicted<=max(acceptedStress,laminarStress+edgeDensity*speed*speed))
                ctx.equilibriumWallStress=predicted;
        }
    }
    const R* suctionEdge=nullptr;
    R suctionSpeed2=0;
    if(ctx.mass<0){
        const R suction=-ctx.mass*speed;
        ctx.equilibriumWallStress=max(suction,ctx.equilibriumWallStress);
        if(accepted){
            suctionEdge=accepted+(c.nodes-1)*(N+4);
            suctionSpeed2=suctionEdge[0]*suctionEdge[0]+suctionEdge[1]*suctionEdge[1];
            if(gasFinite(suctionSpeed2)&&suctionSpeed2>0&&acceptedStress>0){
                const R predicted=acceptedStress*(speed/std::sqrt(suctionSpeed2));
                if(gasFinite(predicted))ctx.equilibriumWallStress=max(suction,predicted);
            }
        }
    }
    const bool localStress=c.localStressCorrection&&ctx.mass!=0;
    for(int d=0;d<2;++d)ctx.equilibriumWallTraction[d]=speed>0
        ?ctx.equilibriumWallStress*ctx.edgeU[d]/speed:R(0);
    const R edgeTemperatureOffset=in.matching.temperature-in.temperature;
    if(!in.adiabatic)
        ctx.temperatureCoordinate=WallTemperatureCoordinate<R>::between(edgeTemperatureOffset,in.matchingDistance);
    const R edgeDeparture=ctx.temperatureCoordinate.departure(in.matchingDistance,edgeTemperatureOffset);
    const auto seed=[&](int i,R fraction,bool linear){
        R shape=fraction;
        if(!linear&&ctx.mass<0&&laminarStress>0){
            const R pe=ctx.mass*speed/laminarStress;
            if(pe<0&&gasFinite(pe))shape=std::expm1(pe*fraction)/std::expm1(pe);
        }
        for(int d=0;d<2;++d)w.state[i][d]=shape*ctx.edgeU[d];
        const R wallOffset=in.adiabatic?R(0):in.prescribedTemperatureLow;
        w.state[i][2]=std::fma(R(1)-fraction,wallOffset,fraction*edgeDeparture);
        for(int j=0;j<N-1;++j)w.state[i][3+j]=ctx.coordinate(j,in.matching.massFraction[ctx.independent[j]]);
        w.state[i][N+2]=0;w.state[i][N+3]=1;
    };
    for(int i=team.rank();i<c.nodes;i+=team.size()){
        const R fraction=std::pow(R(i)/R(c.nodes-1),c.stretch);
        w.y[i]=in.matchingDistance*fraction;
        if(accepted){
            for(int j=0;j<N+4;++j)w.state[i][j]=accepted[i*(N+4)+j];
            if(suctionEdge&&suctionSpeed2>0&&gasFinite(suctionSpeed2)){
                const R along=(w.state[i][0]*suctionEdge[0]+w.state[i][1]*suctionEdge[1])/suctionSpeed2;
                if(gasFinite(along))for(int d=0;d<2;++d)w.state[i][d]=along*ctx.edgeU[d];
            }
            w.state[i][2]=ctx.temperatureCoordinate.departure(w.y[i],w.state[i][2]);
            continue;
        }
        seed(i,fraction,false);
    }
    team.sync();
    const R requested=c.absoluteTolerance+c.relativeTolerance;
    const R tolerance=in.heatBalanceTarget>0
        ?c.absoluteTolerance+min(c.relativeTolerance,in.heatBalanceTarget):requested;
    R norm=std::numeric_limits<R>::infinity();
    R previousStress=0,previousDefect=0,lower=0,upper=0;
    bool previous=false,hasLower=false,hasUpper=false;
    int updates=0,searchesRemaining=c.maxIterations;
    const R coupledTolerance=c.equilibriumKappa!=0?max(tolerance,std::sqrt(std::numeric_limits<R>::epsilon())):tolerance;
    R innerTolerance=accepted&&ctx.mass==0?tolerance:coupledTolerance;
    const bool warmBlowing=accepted&&ctx.mass>0&&localStress&&c.equilibriumKappa>0;
    int reserved=(warmBlowing||(ctx.mass<0&&localStress&&c.equilibriumKappa>0))?searchesRemaining/2:0;
    searchesRemaining-=reserved;
    const bool shareIntervals=c.nodes<team.size()&&ctx.trialStorageComplete;
    {
        bool converged=false;
        bool solved=solveImpermeableOde(in,c,ctx,w,team,tolerance,laminarStress,norm,updates,converged);
        if constexpr(N>1)
            if(!solved)solved=solveSpeciesOde(in,c,ctx,w,team,tolerance,laminarStress,norm,updates,converged);
        if(solved){
            bool published=false;
            if(team.leader()){
                status.code=converged?WallCode::Success:WallCode::NonConvergence;
                status.iteration=updates;status.residual=norm;
                if(!converged)wallWarning(in,ugkp::diagnostics::Code::AccuracyResidual,2433,norm,tolerance);
                published=publishLayer(in,c,ctx,w,updates,norm,output,false,true,
                    in.model.mode==GasMode::MixtureChemistry);
                if(!published)fail(status,WallCode::InadmissibleState);
            }
            return team.broadcast(published);
        }
        if(updates>0){
            const int remaining=c.maxIterations-updates;
            reserved=min(reserved,remaining/2);
            searchesRemaining=remaining-reserved;
        }
    }

    // Store deviations from the current wall trace. The public profile
    // and warm-start history are restored to physical mass fractions.
    const auto recenter=[&](){
        if constexpr(N>1){
            R shift[N-1];
            for(int j=0;j<N-1;++j)shift[j]=w.state[0][3+j];
            team.sync();
            for(int j=0;j<N-1;++j)ctx.fractionOrigin[j]+=shift[j];
            for(int i=team.rank();i<c.nodes;i+=team.size())
                for(int j=0;j<N-1;++j)w.state[i][3+j]-=shift[j];
            team.sync();
        }
    };
    const auto publishProfile=[&](bool published){
        if(!publishTemperatureOffsets(ctx.temperatureCoordinate,c.nodes,w,team,published))return false;
        if constexpr(N>1){
            for(int i=team.rank();i<c.nodes;i+=team.size())
                for(int j=0;j<N-1;++j)w.state[i][3+j]=ctx.fraction(j,w.state[i][3+j]);
            team.sync();
        }
        return true;
    };
    recenter();
    bool shifted=false;
    for(int outer=0;outer<c.maxIterations;++outer){
        for(int d=0;d<2;++d)ctx.scale[d]=max(molecularMomentumScale[d],ctx.equilibriumWallStress);
        if(!allResidual(in,c,ctx,w.state,w.y,w.residual,norm,team,
            static_cast<const WallInput<R,N,TableReal>*>(nullptr),nullptr,true,shareIntervals?w.upper:nullptr)){
            if(team.leader())fail(status,WallCode::InadmissibleState);
            return false;
        }
        while(norm>innerTolerance&&updates<c.maxIterations&&searchesRemaining>0){
            if(!newtonStep(in,c,ctx,w,team,shareIntervals)){
                if(team.leader())fail(status,WallCode::SingularJacobian);
                return false;
            }
            R alpha=0;
            if(!applyLayerNewtonUpdate(in,c,ctx,w,norm,alpha,team,&searchesRemaining)){
                if(team.leader())fail(status,WallCode::InadmissibleState);
                return false;
            }
            ++updates;
            if(alpha==0)break;
        }
        if(!gasFinite(norm))break;
        const bool stalled=norm>innerTolerance;
        R measuredStress=0,measuredTraction[2]{};bool measured=true;
        if(team.leader()){
            LayerFlux<R,N> first;
            if(shareIntervals)loadIntervalFlux(w.upper[0],first);
            else measured=intervalFlux(in,c,ctx,w.state[0],w.state[1],w.y[0],w.y[1],first);
            if(measured)measuredStress=std::sqrt(first.momentum[0]*first.momentum[0]
                                            +first.momentum[1]*first.momentum[1]);
            if(measured)for(int d=0;d<2;++d)measuredTraction[d]=-first.momentum[d];
            measured=measured&&gasFinite(measuredStress);
        }
        if(!team.broadcast(measured)){
            if(team.leader())fail(status,WallCode::InadmissibleState);
            return false;
        }
        measuredStress=team.broadcast(measuredStress);
        if(localStress)for(int d=0;d<2;++d)measuredTraction[d]=team.broadcast(measuredTraction[d]);
        const R stress=ctx.equilibriumWallStress,defect=measuredStress-stress;
        const R scale=max(laminarStress,max(stress,measuredStress));
        R shearResidual=c.equilibriumKappa==0?R(0):(scale>0?abs(defect)/scale:R(0));
        if(localStress&&c.equilibriumKappa!=0){
            const R vectorDefect=std::hypot(measuredTraction[0]-ctx.equilibriumWallTraction[0],
                measuredTraction[1]-ctx.equilibriumWallTraction[1]);
            shearResidual=max(shearResidual,scale>0?vectorDefect/scale:vectorDefect);
        }
        norm=max(norm,shearResidual);
        const bool ended=updates>=c.maxIterations||outer+1>=c.maxIterations;
        if(norm<=tolerance||(norm<=requested&&(stalled||ended||searchesRemaining==0))){
            bool published=false;
            if(team.leader()){
                status.code=WallCode::Success;status.iteration=updates;status.residual=norm;
                published=publishLayer(in,c,ctx,w,updates,norm,output,false,shareIntervals);
                if(!published)fail(status,WallCode::InadmissibleState);
            }
            return publishProfile(published);
        }
        if(reserved&&!warmBlowing&&norm<=requested){
            searchesRemaining+=reserved;reserved=0;
        }
        if(reserved&&(stalled||searchesRemaining==0||(warmBlowing&&R(updates)*updates>=c.maxIterations))
            &&!ended){
            searchesRemaining+=reserved;reserved=0;
            previous=hasLower=hasUpper=false;
            innerTolerance=coupledTolerance;
            ctx.equilibriumWallStress=laminarStress;
            for(int d=0;d<2;++d)ctx.equilibriumWallTraction[d]=speed>0
                ?laminarStress*(ctx.edgeU[d]/speed):R(0);
            for(int i=team.rank();i<c.nodes;i+=team.size())seed(i,w.y[i]/in.matchingDistance,true);
            team.sync();
            ++updates;
            continue;
        }
        if(ended||searchesRemaining==0)break;
        if(stalled&&!shifted&&N>1){
            recenter();shifted=true;continue;
        }
        if(shearResidual<=tolerance){
            if(stalled&&(ctx.mass!=0||in.adiabatic||!recenterTemperatureDeparture(
                ctx.temperatureCoordinate,c.nodes,w,edgeTemperatureOffset,requested,team)))break;
            innerTolerance=tolerance;
            continue;
        }
        innerTolerance=max(tolerance,min(innerTolerance,shearResidual*R(.1)));

        if(ctx.mass!=0&&((hasUpper&&stress>=upper&&defect>0)||(hasLower&&stress<=lower&&defect<0)
            ||(hasLower&&hasUpper&&upper-lower<=tolerance*scale)||stalled)){
            hasLower=false;hasUpper=false;previous=false;
        }
        if(defect>0){lower=stress;hasLower=true;}
        else {upper=stress;hasUpper=true;}
        const bool unbracketedBlowing=localStress&&ctx.mass>0&&!(hasLower&&hasUpper);
        const R minimumSecant=unbracketedBlowing&&defect<0?stress/R(2):R(0);
        R next=measuredStress;
        if(unbracketedBlowing&&previous&&!stalled){
            if(defect<0)next=min(measuredStress,minimumSecant);
            if(defect>0)next=max(measuredStress,R(2)*stress);
        }
        if(previous&&defect!=previousDefect){
            const R secant=stress-defect*(stress-previousStress)/(defect-previousDefect);
            if(gasFinite(secant)&&secant>=minimumSecant&&((hasLower&&hasUpper)||abs(secant-stress)<=R(2)*scale)
                &&(!hasLower||secant>lower)
                &&(!hasUpper||secant<upper))next=secant;
        }
        if(hasLower&&hasUpper&&(!(next>lower)||!(next<upper)))next=(lower+upper)/R(2);
        if(!gasFinite(next)||next<0)break;
        previous=true;previousStress=stress;previousDefect=defect;
        ctx.equilibriumWallStress=next;
        if(localStress)for(int d=0;d<2;++d)ctx.equilibriumWallTraction[d]=measuredStress>0
            ?next*measuredTraction[d]/measuredStress:R(0);
        ++updates;
    }
    bool published=false;
    if(team.leader()){
        status.iteration=updates;status.residual=norm;
        if(!gasFinite(norm)){
            fail(status,WallCode::InadmissibleState);
            wallFatal(in,ugkp::diagnostics::Code::NonFinite,2433,norm);
        }else{
            status.code=WallCode::NonConvergence;
            wallWarning(in,ugkp::diagnostics::Code::AccuracyResidual,2433,norm,tolerance);
            published=publishLayer(in,c,ctx,w,updates,norm,output);
            if(!published)fail(status,WallCode::InadmissibleState);
        }
    }
    return publishProfile(published);
}

template<class R,int N,int M,class TableReal=R>
UGKWP_GAS_HD inline typename std::enable_if<std::is_same<R,WallReal>::value,bool>::type
evaluateEquilibriumOdeWallLayer(const WallInput<R,N,TableReal>& in,
 const WallModelConfig<R>& c,WallWorkspace<R,N,M>& w,WallOutput<R,N>& out,WallStatus& status){
    return evaluateEquilibriumOdeWallLayerImpl(in,c,w,out,status);
}
template<class S,int N,int M>
UGKWP_GAS_HD inline typename std::enable_if<!std::is_same<S,WallReal>::value,bool>::type
evaluateEquilibriumOdeWallLayer(const WallInput<S,N>& in,
 const WallModelConfig<S>& c,WallWorkspace<S,N,M>& w,WallOutput<S,N>& out,WallStatus& status){
    const auto promoted=detail::wallComputationInput(in);
    const auto controls=detail::wallComputationConfig(c);
    WallOutput<WallReal,N> result;
    if(!evaluateEquilibriumOdeWallLayerImpl(promoted,controls,w,result,status))return false;
    if(!detail::publishWallPrecision(in,result,out))return detail::fail(status,WallCode::InadmissibleState);
    return true;
}
}}

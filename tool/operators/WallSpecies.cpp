#include "gasWall/EquilibriumOdeWallLayer.H"
#include "gasTransport/GasBoundaryLayerEvaluation.H"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <memory>

namespace {
using namespace ugkwp;
using namespace ugkwp::gaswall;
using R=WallReal;
constexpr int M=32;

void near(R actual,double expected,double scale,const char* name){
    const double error=std::abs(actual-expected)/scale;
    if(!(error<=96*std::numeric_limits<R>::epsilon())){
        std::cerr<<name<<" actual="<<actual<<" expected="<<expected<<" normalized error="<<error<<'\n';
        throw std::runtime_error(name);
    }
}

template<int N> R contact(const WallInput<R,N>& in,const WallOutput<R,N>& out)
{
    struct State
    {
        GasSpeciesState<R,N> gasSpecies{};
        GasBoundaryLayerState<R> gasBoundaryLayer{};
        struct {WallModelConfig<R> config; int faces[1]{};} gasBoundaryLayerModel{};
        ugkp::diagnostics::DeviceContext* diagnostics=nullptr;
        int nInternalFaces=0,nFaces=1;
        bool particleStuckModelConfigured=true,particlesMayBePresent=true;
        int particleStuckCandidateMask[1]{},riemannBoundaryKind[1]{2};
        const int* facePeriodicPair=nullptr;
        R boundaryHeatPower[1]{},gasPhiRhoE[1]{},rho[1]{1},faceWeight[1]{};
        const R* epsGPrev=nullptr;
        int nCells=1,faceOwner[1]{0},faceNeighbour[1]{-1};
    } state;
    state.gasSpecies.mode=GasMode::MixtureFrozen;
    state.gasBoundaryLayerModel.config.model=BoundaryLayerModel::EquilibriumOde;
    GasBoundaryLayerExchange<R> exchange;
    GasBoundaryLayerSstClosure<R> closure;
    R flux[N]{};
    const int slot=0;
    int status=0;
    auto& wall=state.gasBoundaryLayer;
    wall.count=1;wall.enabled=true;wall.faceSlot=&slot;
    wall.exchange=&exchange;wall.sst=&closure;wall.speciesFlux=flux;wall.status=&status;
    const R area=R(.004),sweep=R(.03);
    const auto evaluate=[&](){
        if(!publishGasBoundaryLayerOutput(state,slot,in,out,area,sweep)||!exchange.ready)
            throw std::runtime_error("wall exchange");
        return exchange;
    };
    if(usesExplicitWallHeat(state,0))throw std::runtime_error("uncoupled heat");
    const auto full=evaluate();
    state.particleStuckCandidateMask[0]=1;
    if(!usesExplicitWallHeat(state,0))throw std::runtime_error("missing wall contact area");
    const auto split=evaluate();
    if(split.mass!=full.mass||split.momentumX!=full.momentumX||split.momentumY!=full.momentumY
        ||split.momentumZ!=full.momentumZ||split.k!=full.k)throw std::runtime_error("wall mechanical flux");
    for(int k=0;k<N;++k)near(flux[k],-area*out.wallSpeciesFlux[k],1,"wall species exchange");
    const double scale=1+std::abs(full.energy)+std::abs(split.energy)+area*std::abs(out.conductiveHeatFlux);
    state.gasPhiRhoE[0]=split.energy;
    const R aperture=R(.71);
    state.epsGPrev=&aperture;
    for(const R covered:{R(0),R(.375),R(1)}){
        R exposed;
        if(!wallHeatExposedFraction(area,area*covered,exposed))throw std::runtime_error("wall exposure");
        const R heat=-exposed*out.conductiveHeatFlux*area;
        near(split.energy+heat,full.energy+area*covered*out.conductiveHeatFlux,scale,"wall heat partition");
        near(exposedWallEnergyFlux(state,0,heat),
             aperture*full.energy+(aperture-exposed)*area*out.conductiveHeatFlux,scale,"solid exchange");
        wall.enabled=false;
        near(exposedWallEnergyFlux(state,0,heat),heat,scale,"algebraic wall");
        wall.enabled=true;
    }
    state.particlesMayBePresent=false;
    if(usesExplicitWallHeat(state,0)||evaluate().energy!=full.energy)throw std::runtime_error("pure gas heat");
    return split.energy;
}

template<int N> void run(){
    auto work=std::make_unique<WallWorkspace<R,N,M>>();
    SpeciesThermoData<R> species[N]{};
    R coeff[3*N]{};
    WallInput<R,N> in;
    WallModelConfig<R> cfg;
    cfg.equilibriumKappa=0;
    cfg.model=BoundaryLayerModel::EquilibriumOde;
    cfg.nodes=16;cfg.stretch=1;
    cfg.relativeTolerance=R(32)*std::numeric_limits<R>::epsilon();
    cfg.absoluteTolerance=R(4)*std::numeric_limits<R>::epsilon();
    in.pressure=R(2e5);in.temperature=R(450);in.matching.temperature=R(1100);
    in.normal[1]=1;in.ownerDistance=in.matchingDistance=R(.0007);
    in.model.conductivity=R(.055);in.model.viscosity=R(4.3e-5);
    in.model.thermo={species,coeff,3*N};
    double cp0=0,cp1=0;
    for(int k=0;k<N;++k){
        const R y=R(2*(1+k))/R(N*(N+1));in.matching.massFraction[k]=y;
        species[k].coefficientOffset=3*k;
        species[k].molarMass=R(.025+k*.002);
        species[k].minTemperature=1;species[k].maxTemperature=6000;
        coeff[3*k]=R(1100+k*120);coeff[3*k+1]=R(.1+k*.02);
        coeff[3*k+2]=R(k*100000);
        cp0+=double(y)*coeff[3*k];cp1+=double(y)*coeff[3*k+1];
        in.model.diffusivity[k]=R((k+1)*1e-5);
    }
    for(int mode=0;mode<3;++mode){
        const double u=mode==1?0:180;
        in.matching.velocity[0]=R(u);
        in.model.molecularPrandtl=mode==1?R(.73):R(0);
        in.adiabatic=mode==2;
        WallOutput<R,N> out;
        WallStatus status;
        if(!evaluateEquilibriumOdeWallLayer(in,cfg,*work,out,status)||status.code!=WallCode::Success){
            std::cerr<<"N="<<N<<" mode="<<mode<<" status="<<int(status.code)<<" residual="<<status.residual<<'\n';
            throw std::runtime_error("wall solve");
        }
        const double mu=in.model.viscosity,depth=in.matchingDistance;
        const double k=mode==1?mu*(cp0+cp1*.5*(in.temperature+in.matching.temperature))/in.model.molecularPrandtl
            :in.model.conductivity;
        const double q=mode==2?0:(k*(in.temperature-in.matching.temperature)-mu*u*u*.5)/depth;
        const R sealed=contact(in,out);
        if constexpr(N>1){
            auto counterflow=out;
            const R transport=R(.125);
            counterflow.wallSpeciesFlux[0]=transport;
            counterflow.wallSpeciesFlux[N-1]=-transport;
            const double T=out.traceTemperature;
            const auto h=[&](int j){return coeff[3*j+2]+T*(coeff[3*j]+.5*T*coeff[3*j+1]);};
            const double delta=.004*transport*(h(N-1)-h(0));
            near(contact(in,counterflow)-sealed,delta,std::abs(delta)+std::abs(sealed),"counterflow enthalpy");
        }
        near(out.conductiveHeatFlux,q,k*in.matching.temperature/depth,"wall heat");
        near(out.traction[0],mu*u/depth,mu*180/depth,"traction");
        if(mode==2)near(out.traceTemperature,in.matching.temperature+mu*u*u/(2*k),in.matching.temperature,"recovery temperature");
        for(int j=0;j<N;++j){
            near(out.traceMassFraction[j],in.matching.massFraction[j],1,"composition");
            near(out.matchingSpeciesFlux[j],0,1,"species flux");
            near(out.speciesBalanceResidual[j],0,1,"species balance");
        }
    }
    std::cout<<"impermeable fp="<<8*sizeof(R)<<" N="<<N<<" PASS\n";
}

template<int N> void permeation(double damkohler=.35){
    static_assert(N>=2);
    auto work=std::make_unique<WallWorkspace<R,N,M>>();
    SpeciesThermoData<R> species[N]{};
    R coeff[3*N]{};
    WallInput<R,N> in;
    WallModelConfig<R> cfg;
    cfg.equilibriumKappa=0;cfg.maxIterations=70;
    cfg.model=BoundaryLayerModel::EquilibriumOde;
    cfg.nodes=12;cfg.stretch=damkohler>1?R(2):R(1);
    cfg.relativeTolerance=R(8)*std::numeric_limits<R>::epsilon();
    cfg.absoluteTolerance=R(2)*std::numeric_limits<R>::epsilon();
    if(damkohler>1){
        cfg.relativeTolerance=std::min(cfg.relativeTolerance,R(1e-8));
        cfg.absoluteTolerance=std::min(cfg.absoluteTolerance,R(1e-10));
    }
    in.pressure=R(2e5);in.temperature=in.matching.temperature=R(600);
    in.normal[1]=1;in.ownerDistance=in.matchingDistance=R(.0008);
    in.model.conductivity=R(.05);in.model.viscosity=R(4.3e-5);
    in.model.thermo={species,coeff,3*N};
    const R D=R(1e-5),molarMass=R(.029);
    for(int k=0;k<N;++k){
        in.matching.massFraction[k]=k==N-1?R(1)-R(.125)*(N-1):R(.125);
        species[k].coefficientOffset=3*k;
        species[k].molarMass=molarMass;
        species[k].minTemperature=1;species[k].maxTemperature=6000;
        coeff[3*k]=R(1100);in.model.diffusivity[k]=damkohler>1&&k>=2?D*(k+1):D;
    }
    const double rho=double(in.pressure)*molarMass/(universalGasConstant<double>()*in.temperature);
    const double L=in.matchingDistance,ds=L/(cfg.nodes-1),scale=rho*D/L;
    GasReactionData<R> reaction{};
    GasStoichTerm<R> reactant{0,R(1)},product{1,R(1)};
    reaction.reactantCount=reaction.productCount=1;
    reaction.highRate.preExponential=R(damkohler*D/(L*L));
    const double theta=std::acosh(1.+reaction.highRate.preExponential*ds*ds/(2*D));
    for(int mode=-1;mode<=1;++mode){
        if(damkohler>1&&mode)continue;
        const double mass=R(mode*.2*scale);
        for(int k=0;k<N;++k)in.massFlux[k]=R(mass*(in.matching.massFraction[k]+
            (k==0?.0625:(k==N-1?-.0625:0))));
        auto& mech=in.model.mechanism;
        in.model.mode=mode?GasMode::MixtureFrozen:GasMode::MixtureChemistry;
        if(!mode){
            mech.reactions=&reaction;mech.reactants=&reactant;mech.products=&product;
            mech.reactionCount=mech.reactantTermCount=mech.productTermCount=1;
        }
        WallOutput<R,N> out;
        WallStatus status;
        if(!evaluateEquilibriumOdeWallLayer(in,cfg,*work,out,status)||status.code!=WallCode::Success){
            std::cerr<<"N="<<N<<" mode="<<mode<<" status="<<int(status.code)<<" residual="<<status.residual<<'\n';
            throw std::runtime_error("species wall solve");
        }
        double shape[M]{1.},q=0;
        for(int i=0;i<cfg.nodes-1;++i){
            const double dx=double(work->y[i+1])-work->y[i];
            const double volume=(double(work->y[i+1])-(i?work->y[i-1]:0))*.5;
            q+=volume*reaction.highRate.preExponential*shape[i];
            shape[i+1]=shape[i]+dx*q/D;
        }
        for(int i=0;i<cfg.nodes;++i){
            const double x=work->y[i],a=in.matching.massFraction[0];
            const double y=mode? a+(in.massFlux[0]/mass-a)*(-std::expm1(mass*(x-L)/(rho*D)))
                :cfg.stretch==1?a*std::cosh(i*theta)/std::cosh((cfg.nodes-1)*theta)
                :a*shape[i]/shape[cfg.nodes-1];
            near(work->state[i][3],y,1,"profile");
            if(i==0)near(out.traceMassFraction[0],y,1,"trace");
        }
        contact(in,out);
        near(out.conductiveHeatFlux,0,in.model.conductivity*in.temperature/L,"isothermal flux");
        for(int k=0;k<N;++k){
            near(out.speciesBalanceResidual[k],0,scale,"source balance");
            if(std::abs(out.speciesBalanceResidual[k])>cfg.relativeTolerance+cfg.absoluteTolerance)
                throw std::runtime_error("published source balance");
            if(mode)near(out.matchingSpeciesFlux[k],in.massFlux[k],scale,"permeation flux");
        }
        if(!mode){
            double total=0;
            for(int i=0;i<cfg.nodes;++i){
                const double width=.5*((i+1<cfg.nodes?double(work->y[i+1]):L)
                    -(i>0?double(work->y[i-1]):0.));
                total+=rho*width*reaction.highRate.preExponential*double(work->state[i][3]);
            }
            near(out.reactionIntegral[0],-total,scale,"integrated consumption");
            near(out.reactionIntegral[1],total,scale,"integrated production");
            for(int k=2;k<N;++k)near(out.reactionIntegral[k],0,scale,"integrated inert");
        }
        if(!mode&&!(out.reactionIntegral[0]<0&&out.reactionIntegral[1]>0))
            throw std::runtime_error("missing wall chemistry");
    }
    std::cout<<"permeable/reactive fp="<<8*sizeof(R)<<" N="<<N<<" Da="<<damkohler<<" PASS\n";
}

template<int N> void counterDiffusion(){
    auto work=std::make_unique<WallWorkspace<R,N,M>>();
    WallInput<R,N> in;
    WallModelConfig<R> cfg;
    cfg.model=BoundaryLayerModel::EquilibriumOde;
    cfg.nodes=8;cfg.stretch=2;cfg.maxIterations=100;
    cfg.relativeTolerance=R(1e-8);cfg.absoluteTolerance=R(1e-10);
    SpeciesThermoData<R> species[N]{};
    R coefficients[3*N]{};
    in.model.thermo={species,coefficients,3*N};
    in.model.molecularPrandtl=R(.72);
    in.model.viscosity=R(6e-5);
    in.temperature=R(350);in.pressure=R(8e5);
    in.normal[1]=1;in.matchingDistance=R(.0007);in.ownerDistance=R(.00035);
    for(int k=0;k<N;++k){
        in.matching.massFraction[k]=R(2*(1+k))/R(N*(N+1));
        species[k].coefficientOffset=3*k;
        species[k].molarMass=R(.028+k*.001);
        species[k].minTemperature=1;species[k].maxTemperature=6000;
        coefficients[3*k]=R(1300+k*50);
        coefficients[3*k+2]=R(100000*k);
    }
    for(double ratio:{1.,10.,100.})
    for(double speed:{0.,600.,1600.})
    for(double net:{-.001,0.,.001})
    for(double flux:{-.0002,.0002}){
        in.matching.velocity[0]=R(speed);in.matching.temperature=R(1900);
        for(int k=0;k<N;++k)in.model.diffusivity[k]=R(2e-5*std::pow(ratio,double(k)/(N-1)));
        in.massFlux[0]=R(flux+net);in.massFlux[N-1]=R(-flux);
        WallOutput<R,N> out;
        WallStatus status;
        if(!evaluateEquilibriumOdeWallLayer(in,cfg,*work,out,status)||status.code!=WallCode::Success){
            std::cerr<<"N="<<N<<" ratio="<<ratio<<" u="<<speed<<" net="<<net
                <<" flux="<<flux<<" residual="<<status.residual<<'\n';
            throw std::runtime_error("prescribed wall diffusion");
        }
        double sum=0;
        for(int k=0;k<N;++k){
            if(!(out.traceMassFraction[k]>=0&&out.traceMassFraction[k]<=1))
                throw std::runtime_error("counterdiffusion trace");
            sum+=out.traceMassFraction[k];
            if(!(std::abs(out.matchingSpeciesFlux[k]-in.massFlux[k])<=cfg.absoluteTolerance+cfg.relativeTolerance))
                throw std::runtime_error("counterdiffusion balance");
        }
        near(R(sum),1,1,"trace closure");
        if(!std::isfinite(out.conductiveHeatFlux)||!std::isfinite(out.traction[0]))
            throw std::runtime_error("counterdiffusion energy");
    }
    std::cout<<"counterdiffusion fp="<<8*sizeof(R)<<" N="<<N<<" PASS\n";
}

template<int N> void suction(){
    static_assert(N>=3);
    auto work=std::make_unique<WallWorkspace<R,N,M>>();
    SpeciesThermoData<R> species[N]{};
    R coeff[3*N]{};
    WallInput<R,N> in;
    WallModelConfig<R> cfg;
    cfg.nodes=8;cfg.stretch=R(2);cfg.equilibriumKappa=0;cfg.maxIterations=80;
    cfg.model=BoundaryLayerModel::EquilibriumOde;
    cfg.relativeTolerance=R(32)*std::numeric_limits<R>::epsilon();
    cfg.absoluteTolerance=R(4)*std::numeric_limits<R>::epsilon();
    in.model.mode=GasMode::MixtureFrozen;
    in.pressure=R(3.e5);in.temperature=in.matching.temperature=R(750);
    in.normal[1]=1;in.ownerDistance=in.matchingDistance=R(.001);
    in.model.conductivity=R(.06);in.model.viscosity=R(4.3e-5);
    in.model.thermo={species,coeff,3*N};
    const R D=R(1.e-5),molar=R(.029);
    for(int k=0;k<N;++k){
        species[k].coefficientOffset=3*k;
        species[k].molarMass=molar;
        species[k].minTemperature=1;species[k].maxTemperature=6000;
        coeff[3*k]=R(1100);in.model.diffusivity[k]=k==1?D*3:D;
        in.matching.massFraction[k]=k==N-1?1:0;
    }
    const double rho=double(in.pressure)*molar/(universalGasConstant<double>()*in.temperature);
    const double L=in.matchingDistance;
    const R mass=R(-16*rho*D/L),feed=-mass/R(50);
    in.suctionReference=in.matching.massFraction;
    in.suctionDiffusiveLoss=-mass/R(3);
    in.massFlux[0]=feed;in.massFlux[N-1]=mass-feed;
    WallOutput<R,N> out;
    WallStatus status;
    if(!evaluateEquilibriumOdeWallLayer(in,cfg,*work,out,status)||status.code!=WallCode::Success){
        std::cerr<<"N="<<N<<" status="<<int(status.code)<<" residual="<<status.residual<<'\n';
        throw std::runtime_error("strong suction");
    }
    const double m=double(in.massFlux[0])+in.massFlux[N-1],slope=m-in.suctionDiffusiveLoss;
    const double decay=m/(rho*D),edge=std::exp(decay*L);
    const double trace=feed/(m/(-std::expm1(-decay*L))-slope);
    for(int i=0;i<cfg.nodes;++i){
        const double y=trace*(std::exp(decay*work->y[i])-edge)/(1-edge);
        near(work->state[i][3],y,1,"suction profile");
        if(work->state[i][3]<0||work->state[i][3]>1)throw std::runtime_error("unbounded trace");
    }
    near(out.traceMassFraction[0],trace,1,"suction trace");
    for(int k=0;k<N;++k)near(out.speciesBalanceResidual[k],0,-m,"suction balance");
    std::cout<<"suction fp="<<8*sizeof(R)<<" N="<<N<<" PASS\n";
}
}
int main(){
    counterDiffusion<2>();counterDiffusion<3>();counterDiffusion<5>();
    suction<3>();suction<5>();
    run<1>();run<2>();run<3>();run<5>();
    permeation<2>();permeation<3>();permeation<5>();
    permeation<2>(32);permeation<3>(32);permeation<5>(32);
}

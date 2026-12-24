// Independent plane Couette and Fourier solutions, including non-constant Cp.
#include "gasWall/EquilibriumOdeWallLayer.H"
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
}
int main(){run<1>();run<2>();run<3>();run<5>();}

// Build with the CHMT CUDA flags against either precision tree.
#include "gpu/MaterialBackend.H"
#include "gpu/ImplicitMaterialWindowStorage.cuh"
#include <iostream>
#include <stdexcept>
namespace chmt::implicitWindowGpu {
using ugkp::diagnostics::DeviceContext;
using ugkp::diagnostics::EntityKind;
__device__ void fail(DeviceContext*,unsigned,EntityKind,int,Real){asm("trap;");}
#include "gpu/GasShearRemoval.cuh"
}
using namespace chmt;
struct AcceptedMass {PhysicalReal mass[Nc];};
struct CaptureMass {
    AcceptedMass* data;
    __device__ void operator()(int,int f,const PhysicalReal* mass)const{
        for(int k=0;k<Nc;++k)data[f].mass[k]=mass[k];
    }
};
static int checkSharedDonor(bool shear,bool impact){
    CudaFault fault;
    Buffer<int> cells,offsets,faces;
    Buffer<Real> shearDemand,impactDemand;
    Buffer<SolidQ> base;
    Buffer<MaterialWindowCell> exchange;
    Buffer<ImplicitWindowRemovalSum> prior;
    Buffer<AcceptedMass> output;
    Buffer<ImplicitWindowReport> report;
    Buffer<PhysicalReal> fraction;
    SolidQ q{};q.condensed[0]=3;q.condensed[1]=1;q.pore[0]=PhysicalReal(.25);q.energy=1600;
    ImplicitWindowRemovalSum chemistry{};chemistry.mass[0].add(PhysicalReal(1.5));
    MaterialWindowCell consumed{};consumed.mass[0].add(PhysicalReal(-1.5));
    if(!base.upload({q,q,q},fault)||!exchange.upload({consumed,{},{}},fault)
        ||!prior.upload({chemistry,{},{},{}},fault)||!output.resize(4,fault)
        ||!cells.upload({0,1,2},fault)||!offsets.upload({0,2,3,4},fault)
        ||!faces.upload({0,1,2,3},fault)||(shear&&!shearDemand.upload({1.,impact?0.:3.,0.,impact?0.:1.},fault))
        ||(impact&&!impactDemand.upload({shear?0.:1.,3.,0.,1.},fault))
        ||!report.upload({{}},fault)||!fraction.resize(3,fault))return 2;
    implicitWindowGpu::settleMechanicalRemoval<<<1,128>>>(base.data(),exchange.data(),cells.data(),3,
        offsets.data(),faces.data(),shearDemand.data(),impactDemand.data(),prior.data(),CaptureMass{output.data()},fraction.data(),report.data(),nullptr);
    std::vector<AcceptedMass> result;std::vector<PhysicalReal> cut; ImplicitWindowReport receipt;
    if(!output.download(result,nullptr)||!fraction.download(cut,nullptr)||!report.downloadOne(receipt,nullptr))return 3;
    auto check=[](double got,double want){
        if(!(std::abs(got-want)<(sizeof(PhysicalReal)==4?2.e-4:1.e-11)))throw std::runtime_error("GPU shared donor failure");};
    check(cut[0],.5);check(cut[1],0);check(cut[2],.25);
    check(result[0].mass[0],1.875);check(result[1].mass[0],1.125);check(result[2].mass[0],0);
    check(result[3].mass[1],.25);
    // The first two faces share a donor with half of species zero claimed by chemistry.
    // When both mechanisms are enabled they ask for 1 and 3 kg; only 2 kg are available.
    const auto audit=[&](const MechanicalRemoval& r,Real demand,Real dry){
        check(r.requested,demand);check(r.limitedCells,demand>0?1:0);
        check(r.condensed[0],.75*dry);check(r.condensed[1],.25*dry);
        check(r.poreMass(),dry/16);check(r.energy,400*dry);
    };
    audit(receipt.shear,shear?(impact?1:5):0,shear?(impact?.5:3):0);
    audit(receipt.impact,impact?(shear?4:5):0,impact?(shear?2.5:3):0);
    std::vector<MaterialWindowCell> debit;
    if(!exchange.download(debit,nullptr))return 3;
    check(debit[0].mass[0].value(),-3);check(debit[0].mass[1].value(),-.5);
    check(debit[0].mass[Nc].value(),-.125);check(debit[0].energy.value(),-800);
    check(debit[1].energy.value(),0);check(debit[2].energy.value(),-400);
    std::cout<<"PASS CUDA chemistry + shared donor limits and outflow, shear="<<shear<<" impact="<<impact<<"\n";
    return 0;
}
int main(){
    const Real tol=sizeof(PhysicalReal)==4?2.e-6:1.e-12;
    const auto check=[&](Real got,Real expected){
        if(!std::isfinite(got)||std::abs(got-expected)>tol*std::max(1.,std::abs(expected)))
            throw std::runtime_error("gas shear mismatch "+std::to_string(got)+" vs "+std::to_string(expected));
    };
    const auto shearStageMass=[](const GasShearLaw& l,PhysicalVec3 t,PhysicalVec3 sf,PhysicalReal area,
        PhysicalReal temperature,EnergyReal low,Real dt,PhysicalReal scale){
        return shearMassOnBareArea(l,acceptedShear(t,sf,area,scale),area,temperature,low,dt,1);
    };
    GasShearLaw law;
    law.rate=PhysicalReal(.4);law.criticalStress=PhysicalReal(2.5);
    auto dm=[&](PhysicalReal x,PhysicalReal t=300,PhysicalReal scale=1){
        return shearStageMass(law,{x,0,400},{0,0,2},2,t,0,.25,scale);
    };
    check(dm(0),0);check(dm(2.5),0);check(dm(7.5),.4);
    check(dm(5,300,.5),0);
    law.exponent=2;
    const ShearDetachmentLaw on{2.5,0.05,2},off{};
    check(shearExposureTime(7.5,on,.01),.04);
    check(shearExposureTime(2.5,on,.01),0);
    check(shearExposureTime(7.5,off,.01),0);
    check(shearMassOnBareArea(law,7.5,2,300,0,.25,.25),.2);
    check(shearMassOnBareArea(law,7.5,2,300,0,.25,0),0);
    const auto reaction=substrateImpulse({3,4,110},{3,4,7},{0,0,2},2,.25,.5,1);
    check(reaction.x,.75);check(reaction.y,1);check(reaction.z,110);
    check(dm(7.5),.8);check(dm(-7.5),.8);
    // Opposite shear over the two RK stages cannot cancel an irreversible loss.
    check(.5*dm(-7.5)+.5*dm(7.5),.8);
    check(shearStageMass(law,{400,3,-4},{2,0,0},2,300,0,.25,1),.2);
    law.exponent=PhysicalReal(1.5);check(dm(7.5),.2*std::pow(2.,1.5));
    law.exponent=2;law.onset=300;law.inverseSpan=PhysicalReal(.01);law.strengthLoss=PhysicalReal(.5);
    check(dm(5,290),.2);check(dm(5,350),.2*25./9.);check(dm(5,400),1.8);check(dm(5,500),1.8);

    SolidQ q{};q.condensed[0]=3;q.condensed[1]=1;q.pore[0]=PhysicalReal(.25);q.energy=1600;
    PhysicalReal fraction=0;MaterialWindowCell exchange{};MechanicalRemoval lost{};
    if(!detachMechanicalMaterial(q,exchange,1,fraction,lost))return 1;
    check(fraction,.25);check(lost.dryMass(),1);check(lost.poreMass(),.0625);
    check(lost.energy,400);check(exchange.energy.value(),-400);
    check(exchange.mass[0].value(),-.75);check(exchange.mass[1].value(),-.25);
    check(exchange.mass[Nc].value(),-.0625);
    PhysicsConfig p{};p.nElements=1;
    p.condensed[0].element[0]=1;p.condensed[1].element[0]=2;p.species[0].element[0]=4;
    Budget budget{};debitMechanicalOutflow(budget,p,lost);
    check(budget.boundaryMass,-1.0625);check(budget.boundarySpecies[0],-.0625);
    check(budget.boundaryElements[0],-1.5);check(budget.boundaryEnergy,-400);
    // Shared inventory with prior chemistry and an even smaller pore donor.
    MaterialWindowCell accepted{};accepted.mass[0].add(PhysicalReal(-1.5));
    accepted.mass[Nc].add(PhysicalReal(-.1875));
    MechanicalRemoval limited{};
    if(!detachMechanicalMaterial(q,accepted,3,fraction,limited))return 1;
    check(fraction,.25);check(limited.limitedCells,1);check(limited.dryMass(),1);
    check(accepted.mass[0].value(),-2.25);
    if(accepted.mass[Nc].value() < -q.pore[0])return 1;
    std::cout<<"PASS gas shear projection, RK, threshold, power, weakening, inventory and outflow\n";
    if(int rc=checkSharedDonor(true,false))return rc;
    if(int rc=checkSharedDonor(false,true))return rc;
    return checkSharedDonor(true,true);
}

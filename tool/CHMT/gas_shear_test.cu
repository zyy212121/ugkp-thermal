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
static int checkSharedDonor(){
    CudaFault fault;
    Buffer<int> cells,offsets,faces;
    Buffer<Real> demand;
    Buffer<SolidQ> base;
    Buffer<MaterialWindowCell> exchange;
    Buffer<ImplicitWindowRemovalSum> prior;
    Buffer<ImplicitWindowRemoval> output;
    Buffer<ImplicitWindowReport> report;
    Buffer<PhysicalReal> fraction;
    SolidQ q{};q.condensed[0]=3;q.condensed[1]=1;q.pore[0]=PhysicalReal(.25);q.energy=1600;
    ImplicitWindowRemovalSum chemistry{};chemistry.mass[0].add(PhysicalReal(1.5));
    MaterialWindowCell consumed{};consumed.mass[0].add(PhysicalReal(-1.5));
    if(!base.upload({q,q,q},fault)||!exchange.upload({consumed,{},{}},fault)
        ||!prior.upload({chemistry,{},{},{}},fault)||!output.resize(4,fault)
        ||!cells.upload({0,1,2},fault)||!offsets.upload({0,2,3,4},fault)
        ||!faces.upload({0,1,2,3},fault)||!demand.upload({1.,3.,0.,1.},fault)
        ||!report.upload({{}},fault)||!fraction.resize(3,fault))return 2;
    implicitWindowGpu::settleGasShear<<<1,128>>>(base.data(),exchange.data(),cells.data(),3,
        offsets.data(),faces.data(),demand.data(),prior.data(),output.data(),fraction.data(),report.data(),nullptr);
    std::vector<ImplicitWindowRemoval> result;std::vector<PhysicalReal> cut; ImplicitWindowReport receipt;
    if(!output.download(result,nullptr)||!fraction.download(cut,nullptr)||!report.downloadOne(receipt,nullptr))return 3;
    auto check=[](double got,double want){
        if(!(std::abs(got-want)<(sizeof(PhysicalReal)==4?2.e-4:1.e-11)))throw std::runtime_error("GPU shared donor failure");};
    check(cut[0],.5);check(cut[1],0);check(cut[2],.25);
    check(result[0].mass[0],1.875);check(result[1].mass[0],1.125);check(result[2].mass[0],0);
    check(result[3].mass[1],.25);check(receipt.shear.limitedCells,1);
    check(receipt.shear.dryMass(),3);check(receipt.shear.poreMass(),.1875);check(receipt.shear.energy,1200);
    std::cout<<"PASS CUDA shared donor inventory and inactive face, chemical + shear mass, energy and pore outflow\n";
    return 0;
}
int main(){
    const Real tol=sizeof(PhysicalReal)==4?2.e-6:1.e-12;
    const auto check=[&](Real got,Real expected){
        if(!std::isfinite(got)||std::abs(got-expected)>tol*std::max(1.,std::abs(expected)))
            throw std::runtime_error("gas shear mismatch "+std::to_string(got)+" vs "+std::to_string(expected));
    };
    GasShearLaw law;
    law.rate=PhysicalReal(.4);law.criticalStress=PhysicalReal(2.5);
    auto dm=[&](PhysicalReal x,PhysicalReal t=300,PhysicalReal scale=1){
        return shearStageMass(law,{x,0,400},{0,0,2},2,t,0,.25,scale);
    };
    check(dm(0),0);check(dm(2.5),0);check(dm(7.5),.4);
    check(dm(5,300,.5),0);
    law.exponent=2;
    check(dm(7.5),.8);check(dm(-7.5),.8);
    // Opposite shear over the two RK stages cannot cancel an irreversible loss.
    check(.5*dm(-7.5)+.5*dm(7.5),.8);
    check(shearStageMass(law,{400,3,-4},{2,0,0},2,300,0,.25,1),.2);
    law.exponent=PhysicalReal(1.5);check(dm(7.5),.2*std::pow(2.,1.5));
    law.exponent=2;law.onset=300;law.inverseSpan=PhysicalReal(.01);law.strengthLoss=PhysicalReal(.5);
    check(dm(5,290),.2);check(dm(5,350),.2*25./9.);check(dm(5,400),1.8);check(dm(5,500),1.8);

    SolidQ q{};q.condensed[0]=3;q.condensed[1]=1;q.pore[0]=PhysicalReal(.25);q.energy=1600;
    PhysicalReal fraction=0;MaterialWindowCell exchange{};ShearRemoval lost{};
    if(!detachShearMaterial(q,exchange,1,fraction,lost))return 1;
    check(fraction,.25);check(lost.dryMass(),1);check(lost.poreMass(),.0625);
    check(lost.energy,400);check(exchange.energy.value(),-400);
    check(exchange.mass[0].value(),-.75);check(exchange.mass[1].value(),-.25);
    check(exchange.mass[Nc].value(),-.0625);
    PhysicsConfig p{};p.nElements=1;
    p.condensed[0].element[0]=1;p.condensed[1].element[0]=2;p.species[0].element[0]=4;
    Budget budget{};debitShearOutflow(budget,p,lost);
    check(budget.boundaryMass,-1.0625);check(budget.boundarySpecies[0],-.0625);
    check(budget.boundaryElements[0],-1.5);check(budget.boundaryEnergy,-400);
    // Shared inventory with prior chemistry and an even smaller pore donor.
    MaterialWindowCell accepted{};accepted.mass[0].add(PhysicalReal(-1.5));
    accepted.mass[Nc].add(PhysicalReal(-.1875));
    ShearRemoval limited{};
    if(!detachShearMaterial(q,accepted,3,fraction,limited))return 1;
    check(fraction,.25);check(limited.limitedCells,1);check(limited.dryMass(),1);
    check(accepted.mass[0].value(),-2.25);
    if(accepted.mass[Nc].value() < -q.pore[0])return 1;
    std::cout<<"PASS gas shear projection, RK, threshold, power, weakening, inventory and outflow\n";
    return checkSharedDonor();
}

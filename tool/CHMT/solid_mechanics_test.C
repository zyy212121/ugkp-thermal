// GPU patch test. Link with the CHMT topology and resident mechanics objects.
#include "gpu/Buffer.H"
#include "gpu/CompensatedArithmetic.H"
#include "mechanics/SolidMechanics.H"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace chmt;

int main(){
    HostMesh m;
    m.points=m.referencePoints={{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
    m.facePoints={0,3,2,1,4,5,6,7,0,1,5,4,3,7,6,2,0,4,7,3,1,2,6,5};
    m.faceOffsets={0,4,8,12,16,20,24};m.volumes={1};m.owner.assign(6,0);m.neighbour.assign(6,-1);
    m.cellFaceOffsets={0,6};m.cellFaces=m.boundaryPatch={0,1,2,3,4,5};
    SolidMechanicsOptions o;o.youngModulus=1e10;o.poissonRatio=0.2;o.boundaries.resize(6);
    using Support=MechanicalBoundary::Support;
    std::unique_ptr<SolidMechanics> solver;
    std::vector<Vec3> next;
    HostState state;ModelConfig model;
    model.physics.meshMotion.gasLoads=true;
    model.physics.meshMotion.volumetricExpansionCoefficient=3;
    model.physics.meshMotion.referenceTemperature=300;
    CudaFault fault;DeviceStream stream;
    using Offset=ugkp::gpu::CompensatedValue<EnergyReal>;
    Buffer<Offset> field;Buffer<Vec3> force;
    if(!stream.create(fault))throw std::runtime_error(fault.message);
    auto reset=[&]{
        solver=std::make_unique<SolidMechanics>();state.solidMesh=m;state.surface.solidFace={5};
        model.solidMechanics=o;
    };
    MechanicalReport report;
    std::string error;
    auto attempt=[&](std::vector<double> thermal,double pressure,std::vector<Vec3>* reference=nullptr){
        std::vector<Offset> temperatures;
        for(double e:thermal)temperatures.push_back({EnergyReal(e),EnergyReal(e-EnergyReal(e))});
        if(!field.upload(temperatures,fault)||!force.upload({{-pressure,0,0}},fault))throw std::runtime_error(fault.message);
        MechanicalInput w{stream.get(),field.data(),force.data(),sizeof(Vec3),field.size(),1,300};
        if(reference&&!fault.check(cudaMemcpyAsync(solver->recessionEndpoint(next.size()),next.data(),
            next.size()*sizeof(Vec3),cudaMemcpyHostToDevice,stream.get()),"test recession"))
            throw std::runtime_error(fault.message);
        solver->enqueue(state,reference!=nullptr,model,w,1.);
        return solver->collect(next,reference,report,error);
    };
    auto solve=[&](double e,double pressure=0){
        if(!attempt({e},pressure))throw std::runtime_error(error);
    };
    reset();
    auto check=[](double x,double y){
        if(!(std::abs(x-y)<1e-12)){
            std::cerr.precision(17);std::cerr<<"got "<<x<<" expected "<<y<<'\n';
            throw std::runtime_error("elastic patch mismatch");
        }
    };
    solve(0.001);
    solve(0.001);
    if(report.iterations!=0)throw std::runtime_error("rigid gauge was fed back into PCG");
    check(next[0].x,-0.0005);check(next[6].z,1.0005);
    for(int k=0;k<6;++k){
        const int i=m.facePoints[4*k],j=m.facePoints[4*k+1];
        check(mag(next[i]-next[j]),1.001);
    }
    if(attempt({0},-1)||error.find("unbalanced")==std::string::npos)
        throw std::runtime_error("unbalanced free load accepted");
    // Constant xy shear, including the complementary tractions on the side faces.
    o.boundaries[2].support=Support::Fixed;
    o.boundaries[3].traction={1e6,0,0};o.boundaries[4].traction={0,-1e6,0};o.boundaries[5].traction={0,1e6,0};
    reset();solve(0);
    check(next[3].x,0.00024);
    std::vector<MechanicalField> fields;solver->snapshot(state,model,fields);
    check(fields.at(0).shear.x/1e6,1);
    check(fields.at(0).vonMises/1e6,std::sqrt(3.));
    {
        const double dt=0.125,p=2.e6,tau=1.e6,e=.001;
        const double E=o.youngModulus,v=o.poissonRatio;
        const double lateral=-(E*e+v*p)/(1-v);
        const double axial=e-(p+2*v*lateral)/E;
        const double slip=2*(1+v)*tau/E;
        o.boundaries.assign(6,MechanicalBoundary{});
        o.boundaries[2].support=Support::Fixed;
        o.boundaries[0].traction={0,0,-lateral};
        o.boundaries[1].traction={0,0,lateral};
        o.boundaries[4].traction={-lateral,-tau,0};
        o.boundaries[5].traction={lateral,tau,0};
        reset();
        state.surface.solidFace={3};
        const Offset offset{EnergyReal(e),EnergyReal(e-EnergyReal(e))};
        if(!field.upload({offset},fault)||!force.upload({{tau*dt,-p*dt,0}},fault))
            throw std::runtime_error(fault.message);
        MechanicalInput w{stream.get(),field.data(),force.data(),sizeof(Vec3),1,1,300};
        solver->enqueue(state,false,model,w,dt);
        if(!solver->collect(next,nullptr,report,error))throw std::runtime_error(error);
        for(int i=0;i<8;++i){
            const auto q=m.points[i];
            check(next[i].x,q.x+slip*q.y);
            check(next[i].y,q.y*(1+axial));
            check(next[i].z,q.z);
        }
        solver->snapshot(state,model,fields);
        const auto& f=fields.at(0);
        check(f.diagonal.x/E,lateral/E);
        check(f.diagonal.y/E,-p/E);
        check(f.diagonal.z/E,lateral/E);
        check(f.shear.x/E,tau/E);
        check(f.vonMises/E,std::sqrt((lateral+p)*(lateral+p)+3*tau*tau)/E);
    }
    o.boundaries.assign(6,MechanicalBoundary{});
    m.boundaryKind.assign(6,BoundaryKind::NoSlip);m.boundaryKind[0]=m.boundaryKind[1]=BoundaryKind::Empty;
    m.areaVectors={{0,0,-1},{0,0,1},{0,-1,0},{0,1,0},{-1,0,0},{1,0,0}};
    o.boundaries[0].support=o.boundaries[1].support=Support::Roller;
    ++m.topologyHash;reset();solve(0.001);
    for(int i=0;i<4;++i){
        if(next[i].x!=next[i+4].x||next[i].y!=next[i+4].y||next[i].z!=0||next[i+4].z!=1)
            throw std::runtime_error("broken empty extrusion");
    }
    check(next[1].x-next[0].x,1.0012);
    m.boundaryKind.clear();++m.topologyHash;
    o.boundaries[1].support=Support::Free;
    for(int i:{0,2,4})o.boundaries[i].support=Support::Roller;
    reset();solve(0.001,1e6);
    check(next[6].x,1.0009);check(next[6].y,1.00102);check(next[6].z,1.00102);
    solve(0,1e6);
    check(next[6].x,0.9999);check(next[6].y,1.00002);
    solve(0.001);
    m.points=next;solve(0.001);
    check(next[6].x,1.001);
    if(report.iterations!=0)throw std::runtime_error("unchanged equilibrium not reused");
    for(auto& v:next)v.x*=0.98;
    std::vector<Vec3> reference;
    if(!attempt({0.001},0,&reference))throw std::runtime_error(error);
    check(reference[6].x,0.98);
    m.referencePoints=reference;m.points=next;solve(0.001);check(next[6].x,0.98*1.001);
    solve(0);check(next[6].x,0.98);
    for(auto& bc:o.boundaries)bc.support=Support::Fixed;
    reset();solve(0.01);
    for(int i=0;i<8;++i)check(mag(next[i]-reference[i]),0);
    // A symmetry plane removes pullback leakage normal to that plane.
    // An elastic clamp alone must not remove tangential reference motion.
    o.boundaries[0].geometricSymmetry=true;
    o.boundaries[2].geometricSymmetry=true;
    m.points=m.referencePoints;reset();solve(0);
    for(auto& v:next){v.x-=0.01;v.y+=1e-6;v.z-=2e-6;}
    if(!attempt({0},0,&reference))throw std::runtime_error(error);
    check(reference[0].x,-0.01);check(reference[0].y,0);check(reference[0].z,0);
    check(reference[6].y,1.+1e-6);check(reference[6].z,1.-2e-6);
    o.boundaries[0].geometricSymmetry=o.boundaries[2].geometricSymmetry=false;
    // Two cells, different eigenstrains, confined transversely. Each axial
    // strain must be (1+nu)/(1-nu) times its local eigenstrain at zero axial load.
    m.points=m.referencePoints={{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1},
                                {2,0,0},{2,1,0},{2,0,1},{2,1,1}};
    m.facePoints.insert(m.facePoints.end(),{1,2,9,8,5,10,11,6,1,8,10,5,2,6,11,9,8,9,11,10});
    m.faceOffsets={0,4,8,12,16,20,24,28,32,36,40,44};m.volumes={1,1};
    m.owner={0,0,0,0,0,0,1,1,1,1,1};m.neighbour.assign(11,-1);m.neighbour[5]=1;
    m.cellFaceOffsets={0,6,12};m.cellFaces={0,1,2,3,4,5,5,6,7,8,9,10};
    m.boundaryPatch={0,1,2,3,4,-1,0,1,2,3,5};
    for(auto& bc:o.boundaries)bc.support=Support::Roller;
    o.boundaries[5].support=Support::Free;
    reset();if(!attempt({0.001,-0.0005},0))
        throw std::runtime_error(error);
    check(next[1].x,1.0015);check(next[8].x,2.00075);
    std::cout<<"PASS coupled gas impulse with thermal strain, shear, empty extrusion, nonuniform strain, free, unbalanced, uniaxial, Poisson, repeated solve, recession, cooling and clamp\n";
}

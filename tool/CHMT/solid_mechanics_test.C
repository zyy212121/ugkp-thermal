// Standalone patch test. Link against mechanics/SolidMechanics.C.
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
    SolidMechanics solver;std::vector<Vec3> next;
    std::string error;
    auto solve=[&](double strain,double pressure=0){
        if(!solver.equilibrium(m,m.referencePoints,o,{strain},{5},{{-pressure,0,0}},next,error))
            throw std::runtime_error(error);
    };
    auto check=[](double x,double y){if(!(std::abs(x-y)<1e-12))throw std::runtime_error("elastic patch mismatch");};
    solve(0.001);
    check(next[0].x,-0.0005);check(next[6].z,1.0005);
    for(int k=0;k<6;++k){
        const int i=m.facePoints[4*k],j=m.facePoints[4*k+1];
        check(mag(next[i]-next[j]),1.001);
    }
    if(solver.equilibrium(m,m.referencePoints,o,{0},{5},{{1,0,0}},next,error))
        throw std::runtime_error("unbalanced free load accepted");
    m.boundaryKind.assign(6,BoundaryKind::NoSlip);m.boundaryKind[0]=m.boundaryKind[1]=BoundaryKind::Empty;
    m.areaVectors={{0,0,-1},{0,0,1},{0,-1,0},{0,1,0},{-1,0,0},{1,0,0}};
    o.boundaries[0].support=o.boundaries[1].support=Support::Roller;
    ++m.topologyHash;solve(0.001);
    for(int i=0;i<4;++i){
        if(next[i].x!=next[i+4].x||next[i].y!=next[i+4].y||next[i].z!=0||next[i+4].z!=1)
            throw std::runtime_error("broken empty extrusion");
    }
    check(next[1].x-next[0].x,1.0012);
    m.boundaryKind.clear();++m.topologyHash;
    o.boundaries[1].support=Support::Free;
    for(int i:{0,2,4})o.boundaries[i].support=Support::Roller;
    solve(0.001,1e6);
    check(next[6].x,1.0009);check(next[6].y,1.00102);check(next[6].z,1.00102);
    solve(0,1e6);
    check(next[6].x,0.9999);check(next[6].y,1.00002);
    solve(0.001);
    m.points=next;solve(0.001);
    check(next[6].x,1.001);
    for(auto& v:next)v.x*=0.98;
    std::vector<Vec3> reference;
    if(!moveMaterialReference(m,next,reference,error))throw std::runtime_error(error);
    check(reference[6].x,0.98);
    m.referencePoints=reference;m.points=next;solve(0.001);check(next[6].x,0.98*1.001);
    solve(0);check(next[6].x,0.98);
    for(auto& bc:o.boundaries)bc.support=Support::Fixed;
    solve(0.01);
    for(int i=0;i<8;++i)check(mag(next[i]-reference[i]),0);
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
    if(!solver.equilibrium(m,m.referencePoints,o,{0.001,-0.0005},{},{},next,error))
        throw std::runtime_error(error);
    check(next[1].x,1.0015);check(next[8].x,2.00075);
    std::cout<<"PASS empty extrusion, nonuniform strain, free, unbalanced, uniaxial, Poisson, repeated solve, recession, cooling and clamp\n";
}

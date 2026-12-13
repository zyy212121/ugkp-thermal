#pragma once
#include "mechanics/SolidMechanics.H"
namespace chmt::elastic {
struct Cell { int start,end,first,last; };
struct Tet { int cell,face,a,b,role; };
struct Pair { int cell,i,j; };
struct Corner { int face,vertex; };
struct PatchFace { int patch,load; };
struct Body { int start,end;Vec3 center;double radius; };
struct Graph {
    std::vector<Cell> cells;
    std::vector<Tet> tets;
    std::vector<unsigned char> role;
    std::vector<Pair> pairs;
    std::vector<int> points,cellAt,rows,columns,blockOffsets,terms;
    std::vector<int> row,representative,cornerOffsets,incidenceOffsets,incidence;
    std::vector<Corner> corners;
    std::vector<PatchFace> faces;
    std::vector<Body> bodies;
    std::vector<int> members;
    int emptyAxis=-1;
};
Graph build(const HostMesh&,const SolidMechanicsOptions&,const std::vector<int>&);
}

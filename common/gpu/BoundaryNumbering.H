#ifndef UGKP_GPU_BOUNDARY_NUMBERING_H
#define UGKP_GPU_BOUNDARY_NUMBERING_H
#include <stdexcept>
#include <string>
#include <vector>
namespace ugkp { namespace gpu {
struct BoundaryPatchExtent {
    int start=0,meshFaces=0,finiteVolumeFaces=0;
};
struct BoundaryNumbering {
    int internalFaces=0;
    std::vector<int> slot;
    std::vector<int> mesh;
    int finiteVolumeFace(int meshFace)const{
        if(meshFace<internalFaces)return meshFace;
        const int s=slot[meshFace-internalFaces];
        return s<0?-1:internalFaces+s;
    }
};
inline BoundaryNumbering boundaryNumbering(int internalFaces,int faces,const std::vector<BoundaryPatchExtent>& patches){
    if(internalFaces<0||faces<internalFaces)throw std::invalid_argument("boundary numbering: invalid face extent");
    BoundaryNumbering result;result.internalFaces=internalFaces;
    result.slot.assign(faces-internalFaces,-1);
    int next=internalFaces;
    for(std::size_t p=0;p<patches.size();++p){
        const auto& patch=patches[p];
        if(patch.start!=next||patch.meshFaces<0||patch.start+patch.meshFaces>faces)
            throw std::invalid_argument("boundary numbering: patch "+std::to_string(p)+" does not continue the mesh boundary");
        if(patch.finiteVolumeFaces!=0&&patch.finiteVolumeFaces!=patch.meshFaces)
            throw std::invalid_argument("boundary numbering: patch "+std::to_string(p)+" has "+std::to_string(patch.finiteVolumeFaces)
                +" finite-volume faces for "+std::to_string(patch.meshFaces)+" mesh faces");
        for(int f=0;f<patch.finiteVolumeFaces;++f){
            const int boundary=patch.start-internalFaces+f;
            result.slot[boundary]=int(result.mesh.size());result.mesh.push_back(boundary);
        }
        next+=patch.meshFaces;
    }
    if(next!=faces)throw std::invalid_argument("boundary numbering: patches do not cover the mesh boundary");
    return result;
}
}}
#endif
